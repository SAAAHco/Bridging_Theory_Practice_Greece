# Bridging Theory and Practice: The Implementation Gap in Just Energy Transitions

## A Multi-Framework Stakeholder Analysis of AI Adoption in Post-Lignite Agricultural Regions of Greece

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

---

## Overview

This repository contains the code, data outputs, and supplementary materials for the research paper:

> **"The Implementation Gap in Just Energy Transitions: A Multi-Framework Stakeholder Analysis of AI Adoption in Post-Lignite Agricultural Regions"**

The study examines the disconnect between policy discourse and implementation capacity in Greek coal-dependent regions (Western Macedonia and Megalopolis) undergoing mandated decarbonization by 2028. Using a novel 13-framework analytical approach, we systematically analyze stakeholder interviews (n=20) to reveal critical implementation gaps despite high-level policy commitment.

### Key Findings

- **Severe stakeholder underrepresentation**: Workers (4.8%), women (0.5%), and NGOs (2.5%) critically missing from transition planning
- **Extreme capability deficits**: Awareness at 1.7/10 and capability at 1.3/10, despite resource availability at 10.0/10
- **Resource misallocation**: AI programs over-funded by 18% while job transition programs under-funded by 15%
- **Solution-problem disconnect**: 800 proposed solutions lacking corresponding problem articulation
- **Youth out-migration crisis**: Readiness at 5.8/10 with a performance gap of -7.8 points, threatening the critical mass needed for technology adoption

---

## Repository Structure

```
Bridging_Theory_Practice_Greece/
│
├── README.md                          # This file
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore rules
│
├── SelectedAnalysis.py                # Main analysis script (13 frameworks)
│
├── docs/                              # Supporting documentation
│   ├── Methodology_and_Plot_Explanations.md
│   ├── Visual_Interpretation_Guide.md
│   └── Stakeholder_Analysis_Comprehensive_Report.md
│
└── data/                              # Data directory
    └── README.md                      # Data availability statement
```

---

## The 13-Framework Analytical Approach

| # | Framework | Method | Key Output |
|---|-----------|--------|------------|
| 1 | Missing Voice Analysis | Speaker role coding & representation mapping | Voice distribution across 12 stakeholder categories |
| 2 | Action Gap Mapping | Dual coding of problems vs. solutions | Gap ratios by category |
| 3 | Dependency Network | Network analysis of inter-category relationships | Critical paths & bottlenecks |
| 4 | Trajectory Analysis | Time-series projection with polynomial fitting | 12-period intensity projections |
| 5 | Readiness Assessment | Four-dimensional scoring (CMMI-adapted) | Readiness matrix across dimensions |
| 6 | Intervention Opportunities | Gap-impact prioritization | Ranked intervention points |
| 7 | Stakeholder Power-Interest Grid | Mitchell et al. (1997) framework | Strategic stakeholder mapping |
| 8 | Resource Flow Analysis | Allocation gap analysis (current vs. optimal) | Reallocation recommendations |
| 9 | Reality Check | Discourse intensity vs. objective indicators | Alignment scores |
| 10 | Benchmark Comparison | Performance vs. best-practice regions | Gap-to-aspirational targets |
| 11 | Message Framing | Sentiment analysis of crisis vs. opportunity framing | Engagement projections |
| 12 | Bridge Concept Identification | NLP co-occurrence & network analysis | Strategic bridging terms |
| 13 | Implementation Pathway | Integrated synthesis of Frameworks 1–12 | Comprehensive roadmap |

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/SAAAHco/Bridging_Theory_Practice_Greece.git
cd Bridging_Theory_Practice_Greece

# Install dependencies
pip install -r requirements.txt

# Download required NLTK data (handled automatically by script)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('vader_lexicon'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"

# Download spaCy model
python -m spacy download en_core_web_sm
```

---

## Usage

### Running the Full Analysis (Original Study)

Place your interview transcript file (`FinalTranscript.docx`) in the root directory and run:

```bash
python SelectedAnalysis.py
```

This will execute all 13 analytical frameworks and generate visualizations in a timestamped output folder.

### Using as a Template for Your Own Research

This code is designed to be **reusable**. You can adapt it for any qualitative stakeholder interview analysis in 3 steps:

**Step 1 — Prepare your data:**
Save your interview transcripts as a single `.docx` file. The script reads all text and tables automatically.

**Step 2 — Define your categories:**
Open `SelectedAnalysis.py` and find the `_define_focused_categories()` method. Replace the default categories with your own research themes:

```python
self.categories = {
    'A': {
        'name': 'Your Theme Name',        # e.g., 'Water Scarcity'
        'color': '#FF4444',                # Hex color for plots
        'keywords': [                      # 20-40 search terms
            'drought', 'water shortage', 'irrigation',
            'rainfall', 'aquifer', 'desalination', ...
        ]
    },
    'B': {
        'name': 'Another Theme',
        'color': '#4169E1',
        'keywords': ['keyword1', 'keyword2', ...]
    },
    # Add 3 to 10 categories total
}
```

**Step 3 — Run:**
```python
# From command line
python SelectedAnalysis.py

# Or from Python
from SelectedAnalysis import CompleteAdvancedAnalyzer
analyzer = CompleteAdvancedAnalyzer("your_transcript.docx")
analyzer.run_all_analyses()
```

### Example Use Cases

While originally built for energy transition research, this template works for any multi-stakeholder qualitative analysis, such as community health assessments, urban planning consultations, corporate ESG engagement, agricultural extension evaluations, or educational policy reviews.

---

## Data Availability

Interview transcript data is available upon reasonable request to the corresponding author, subject to ethical approval constraints (participants consented to restricted data sharing). The analysis script generates all figures automatically when run with transcript data.

---

## Citation

If you use this code or methodology in your research, please cite:

```bibtex
@article{ashkanani2025implementation,
  title={The Implementation Gap in Just Energy Transitions: A Multi-Framework 
         Stakeholder Analysis of AI Adoption in Post-Lignite Agricultural Regions},
  author={Ashkanani, Z.},
  year={2025},
  note={Manuscript submitted for publication}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Contact

- **Email:** [Ashkanani@saaah.co](mailto:Ashkanani@saaah.co)
- **GitHub:** [SAAAHco](https://github.com/SAAAHco)

---

## Acknowledgments

This research was conducted as part of the study of just energy transitions in Greek lignite-dependent regions. We thank all interview participants and regional stakeholders for their valuable contributions.
