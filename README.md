<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/profile/hero-dark.png">
  <img alt="Muhammad Junaid Ali Asif Raja — Fractional Deep Learning" src="assets/profile/hero-light.png" width="100%">
</picture>

<p align="center"><i>Fractional Calculus meets Deep Learning.</i></p>

<h1 align="center">Muhammad Junaid Ali Asif Raja</h1>

<p align="center">
  <a href="https://junaidaliop.github.io"><img alt="Portfolio" src="https://img.shields.io/badge/Portfolio-junaidaliop.github.io-7C3AED?style=flat-square&logo=githubpages&logoColor=white"></a>
  <a href="https://scholar.google.com/citations?user=9VTFIJcAAAAJ"><img alt="Google Scholar" src="https://img.shields.io/badge/Scholar-profile-22D3EE?style=flat-square&logo=googlescholar&logoColor=white"></a>
  <a href="https://orcid.org/0009-0008-9249-9983"><img alt="ORCID" src="https://img.shields.io/badge/ORCID-0009--0008--9249--9983-A78BFA?style=flat-square&logo=orcid&logoColor=white"></a>
  <a href="https://junaidaliop.github.io/assets/pdf/cv.pdf"><img alt="CV" src="https://img.shields.io/badge/CV-PDF-22D3EE?style=flat-square&logo=adobeacrobatreader&logoColor=white"></a>
  <a href="mailto:muhammadjunaidaliasifraja@gmail.com"><img alt="Email" src="https://img.shields.io/badge/Email-contact-7C3AED?style=flat-square&logo=protonmail&logoColor=white"></a>
  <br>
  <a href="https://www.linkedin.com/in/muhammad-junaid-ali-asif-raja"><img alt="LinkedIn" src="https://img.shields.io/badge/LinkedIn-profile-7C3AED?style=flat-square&logo=linkedin&logoColor=white"></a>
  <a href="https://x.com/junaidaliop"><img alt="X" src="https://img.shields.io/badge/X-%40junaidaliop-22D3EE?style=flat-square&logo=x&logoColor=white"></a>
  <a href="https://bsky.app/profile/junaidaliop.bsky.social"><img alt="Bluesky" src="https://img.shields.io/badge/Bluesky-%40junaidaliop-A78BFA?style=flat-square&logo=bluesky&logoColor=white"></a>
  <a href="https://www.researchgate.net/profile/Muhammad-Junaid-Ali-Asif-Raja"><img alt="ResearchGate" src="https://img.shields.io/badge/ResearchGate-profile-7C3AED?style=flat-square&logo=researchgate&logoColor=white"></a>
  <a href="https://openreview.net/profile?id=~Muhammad_Junaid_Ali_Asif_Raja1"><img alt="OpenReview" src="https://img.shields.io/badge/OpenReview-profile-22D3EE?style=flat-square"></a>
  <a href="https://dblp.org/pid/392/7487.html"><img alt="dblp" src="https://img.shields.io/badge/dblp-392%2F7487-A78BFA?style=flat-square&logo=dblp&logoColor=white"></a>
  <a href="https://www.webofscience.com/wos/author/record/OHU-6176-2025"><img alt="Web of Science" src="https://img.shields.io/badge/Web%20of%20Science-OHU--6176--2025-7C3AED?style=flat-square&logo=clarivate&logoColor=white"></a>
  <a href="https://www.scopus.com/authid/detail.uri?authorId=59364016000"><img alt="Scopus" src="https://img.shields.io/badge/Scopus-59364016000-22D3EE?style=flat-square&logo=elsevier&logoColor=white"></a>
  <a href="https://openalex.org/A5106889236"><img alt="OpenAlex" src="https://img.shields.io/badge/OpenAlex-A5106889236-A78BFA?style=flat-square"></a>
</p>

```toml
[profile]
name        = "Muhammad Junaid Ali Asif Raja"
role        = "Machine Learning Research"
position    = "PhD Candidate"
lab         = "Fractional Intelligent Computing Lab"
affiliation = "National Yunlin University of Science & Technology"
location    = "Douliu, Taiwan"

[contact]
portfolio   = "https://junaidaliop.github.io"
scholar     = "https://scholar.google.com/citations?user=9VTFIJcAAAAJ"
orcid       = "0009-0008-9249-9983"
cv          = "https://junaidaliop.github.io/assets/pdf/cv.pdf"
email       = "muhammadjunaidaliasifraja@gmail.com"
x           = "https://x.com/junaidaliop"
bluesky     = "https://bsky.app/profile/junaidaliop.bsky.social"

[status]
open-to     = ["collaborations", "internships", "fractional-DL discussions"]
last-update = "2026-12"
```

---

## Fractional Deep Learning

I am working on **Fractional Deep Learning**: a thread within Scientific Machine Learning (SciML) where fractional calculus and deep learning each lend the other something the other lacks. We apply AI/ML to fractional calculus, building intelligent surrogates that replace expensive numerical solves of fractional-order systems. We apply fractional calculus to AI/ML, using memory-aware operators to reshape optimization, architectures, and learned dynamics. That bidirectional exchange is the crux of the field.

The toolkit includes **fractional neural operators**, **fractional physics-inspired neural networks**, **intelligent surrogates** for fractional-order systems, **fractional deep-learning optimization algorithms**, **fractional heuristic algorithms**, and **fractional spiking neural networks**, where the leaky integrate-and-fire cell is lifted into Caputo dynamics. These operators encode long-range memory parametrically: Caputo, Grünwald–Letnikov, Riemann–Liouville. The domains follow the same constraint, wherever memory is the structure rather than the noise.

```python
from dataclasses import dataclass, field

@dataclass(frozen=True)
class FractionalDeepLearning:
    """A SciML thread. AI/ML applied to fractional calculus, and back."""
    methods:  tuple[str, ...] = (
        "fractional neural operators",
        "fractional physics-inspired neural networks",
        "intelligent surrogates",
        "fractional deep-learning optimization algorithms",
        "fractional heuristic algorithms",
        "fractional spiking neural networks",
    )
    domains:  tuple[str, ...] = (
        "fractional-order differential systems",
        "computational neuroscience",
        "medical image analysis",
        "plankton dynamics and aquatic ecology",
        "epidemiology and public health",
        "cyber-physical systems",
        "chaotic and dynamical systems",
        "convolutional neural networks",
        "transformers and large language models",
        "recommender systems",
    )
    alpha:    float = 0.95          # fractional order, Caputo sense
    kernel:   str   = "caputo"      # caputo | grunwald-letnikov | riemann-liouville
    horizon:  int   = 1024          # rollout horizon for long-memory dynamics
    open:     bool  = True          # research direction still taking shape
```

---

## Open questions

> [!IMPORTANT]
> **Q1 · Fractional spiking neural networks for neuromorphic substrates.**
> Neuromorphic substrates are memory-cheap by design. Can fractional spiking neural networks add useful memory to a memory-cheap setup without giving back the efficiency that made it interesting in the first place?

> [!IMPORTANT]
> **Q2 · Fractional optimization at the scale of large language models.**
> Fractional deep-learning optimization algorithms introduce per-parameter memory state, drawn from the full history of the optimization trajectory. Is the bookkeeping feasible at the scale of large language models?

---

## Open source

**[zij](https://github.com/junaidaliop/zij)** — a Canon of deep learning optimizers. One comprehensive reference that brings the field's optimization algorithms together in a single place, paired with a PyTorch library to run them, named after the *zij* astronomical handbooks of al-Khwārizmī. It carries dedicated coverage of fractional-order optimization, the corner of the field closest to my own work.

<p>
  <a href="https://pypi.org/project/zij/"><img alt="PyPI" src="https://img.shields.io/pypi/v/zij?style=flat-square&logo=pypi&logoColor=white&color=7C3AED&labelColor=2D1F4A"></a>
  <a href="https://github.com/junaidaliop/zij"><img alt="Stars" src="https://img.shields.io/github/stars/junaidaliop/zij?style=flat-square&logo=github&logoColor=white&color=22D3EE&labelColor=2D1F4A"></a>
  <a href="https://github.com/junaidaliop/zij/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-A78BFA?style=flat-square&labelColor=2D1F4A"></a>
</p>

```bash
pip install zij
```

---

## Selected work

1. **A Hybrid Neural-Computational Paradigm for Complex Firing Patterns and Excitability Transitions in Fractional Hindmarsh–Rose Neuronal Models.** *Chaos, Solitons & Fractals*, 2025. &nbsp; [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.chaos.2025.116149-A78BFA?style=flat-square&labelColor=2D1F4A)](https://doi.org/10.1016/j.chaos.2025.116149)
2. **Design of Intelligent Bayesian-Regularized Deep Cascaded NARX Neurostructure for Predictive Analysis of FitzHugh–Nagumo Bioelectrical Model in Neuronal Cell Membrane.** *Biomedical Signal Processing and Control*, 2025. &nbsp; [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.bspc.2024.107192-A78BFA?style=flat-square&labelColor=2D1F4A)](https://doi.org/10.1016/j.bspc.2024.107192)
3. **A Hybrid Intelligent Computational Framework for Diverse Firing Patterns in a Fractional-Order Locally Active Memristive Neuron Model.** *Chaos, Solitons & Fractals*, 2026. &nbsp; [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.chaos.2026.118209-A78BFA?style=flat-square&labelColor=2D1F4A)](https://doi.org/10.1016/j.chaos.2026.118209)
4. **Neuro-Computational Surrogates for Aqueous Fractional-Order Nekton–Plankton Spatiotemporal Dynamics Under Toxicant Stress, Refuge Efficacy, and Nutrient Flux Modulation.** *Water Research*, 2026. &nbsp; [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.watres.2025.124754-A78BFA?style=flat-square&labelColor=2D1F4A)](https://doi.org/10.1016/j.watres.2025.124754)
5. **Design of a Fractional-Order Environmental Toxin–Plankton System in Aquatic Ecosystems: A Novel Machine Predictive Expedition with Nonlinear Autoregressive Neuroarchitectures.** *Water Research*, 2025. &nbsp; [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.watres.2025.123640-A78BFA?style=flat-square&labelColor=2D1F4A)](https://doi.org/10.1016/j.watres.2025.123640)
6. **Design of Deep Learning Networks for Nonlinear Delay Differential System for Stuxnet Virus Spread in an Air-Gapped Critical Environment.** *Applied Soft Computing*, 2025. &nbsp; [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.asoc.2025.113091-A78BFA?style=flat-square&labelColor=2D1F4A)](https://doi.org/10.1016/j.asoc.2025.113091)
7. **Machine Learning Knowledge Driven Investigation for Immunity Infused Fractional Industrial Virus Transmission in SCADA Systems.** *Journal of Industrial Information Integration*, 2025. &nbsp; [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.jii.2025.100940-A78BFA?style=flat-square&labelColor=2D1F4A)](https://doi.org/10.1016/j.jii.2025.100940)
8. **Bayesian-Regularized Cascaded Neural Networks for Fractional Asymmetric Carbon–Thermal Nutrient–Plankton Dynamics Under Global Warming and Climatic Perturbations.** *Engineering Applications of Artificial Intelligence*, 2025. &nbsp; [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.engappai.2025.110739-A78BFA?style=flat-square&labelColor=2D1F4A)](https://doi.org/10.1016/j.engappai.2025.110739)

Full record on the [publications page](https://junaidaliop.github.io/publications/).

---

## Education

1. **Direct-entry PhD**, Computer Science & Information Engineering. *National Yunlin University of Science & Technology*, Taiwan. 2024 – present.
2. **BE, Electrical Engineering** (Embedded Systems & Artificial Intelligence). *School of Electrical Engineering & Computer Science (SEECS), National University of Sciences & Technology (NUST)*, Pakistan. 2019 – 2023.

## Honors

**Phi Tau Phi Scholastic Honor Society**, Republic of China chapter, 2025. Top 2% of graduate master's students.

## Mentoring

Mentoring research students in **fractional deep learning** and on **intelligent neural surrogates for nonlinear dynamical system reconstruction**.

## Stack

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Julia" src="https://img.shields.io/badge/Julia-9558B2?style=flat-square&logo=julia&logoColor=white">
  <img alt="MATLAB" src="https://img.shields.io/badge/MATLAB-0076A8?style=flat-square&logo=mathworks&logoColor=white">
  <img alt="LaTeX" src="https://img.shields.io/badge/LaTeX-008080?style=flat-square&logo=latex&logoColor=white">
  <img alt="Markdown" src="https://img.shields.io/badge/Markdown-000000?style=flat-square&logo=markdown&logoColor=white">
  <br>
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="JAX" src="https://img.shields.io/badge/JAX-5B21B6?style=flat-square&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white">
  <img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black">
  <br>
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white">
  <img alt="VS Code" src="https://img.shields.io/badge/VS%20Code-007ACC?style=flat-square&logo=visualstudiocode&logoColor=white">
  <img alt="Git" src="https://img.shields.io/badge/Git-F05032?style=flat-square&logo=git&logoColor=white">
  <img alt="Linux" src="https://img.shields.io/badge/Linux-FCC624?style=flat-square&logo=linux&logoColor=black">
</p>

---

<p align="center">
  <img alt="Fractional Hindmarsh–Rose — time series and (x, y) attractor projection, ground truth vs neural surrogate" src="assets/profile/signature.svg" width="100%">
</p>

<p align="center">
  <img alt="Lorenz system — time series and (x, z) butterfly attractor, ground truth vs neural surrogate" src="assets/profile/lorenz.svg" width="100%">
</p>

<p align="center"><sub>Open to collaborations. Reach me at <a href="mailto:muhammadjunaidaliasifraja@gmail.com">muhammadjunaidaliasifraja@gmail.com</a>.</sub></p>
