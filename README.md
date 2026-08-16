# DecisionOS v2 — Multi-Agent Business Intelligence

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31%2B-FF4B4B.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-green.svg)
![Groq](https://img.shields.io/badge/Groq-llama--3.3--70b-f35c24.svg)

DecisionOS v2 is a **business decision intelligence platform** that combines traditional Machine Learning (Gradient Boosting) with Large Language Models (LLMs) to answer complex business questions with structured, explainable reasoning.

It operates on two real-world datasets—**IBM Telco Churn** and **Rossmann Store Sales**—to provide unified insights across customer retention and sales growth.

### ✨ Key Features
- **4-Agent Pipeline:** A sequential orchestrator using **Llama-3.3-70b** (via Groq).
  1. *Data Agent:* Retrieves metrics.
  2. *Analysis Agent:* Finds trends.
  3. *Risk Agent:* Evaluates downsides.
  4. *Recommendation Agent:* Formulates PROCEED/DELAY/DECLINE decisions.
- **Explainable AI:** Every decision outputs a step-by-step reasoning chain and a confidence score.
- **Embedded ML:** Features high-performing XGBoost models trained on Kaggle-standard datasets:
  - **Churn Model:** 84.08% AUC-ROC.
  - **Sales Model:** 0.59 R² (explains ~60% variance).
- **Premium UI:** A custom-styled, dark-themed Streamlit dashboard serving as an executive command center.

---

## 🏗️ Architecture

```mermaid
graph TD
    User([User Question]) --> Orchestrator
    
    subgraph Data Layer
        DB[(Local CSV/Excel)]
    end
    
    subgraph Multi-Agent Pipeline
        Orchestrator --> DA[Data Agent]
        DA -->|Data Brief| DB
        DB -->|Metrics| DA
        
        DA --> AA[Analysis Agent]
        AA --> RA[Risk Agent]
        RA -->|Risk Score| Rec[Recommendation Agent]
    end
    
    Rec --> Final[Decision Output]
    Final --> UI[Streamlit Command Centre]
```

---

## 🚀 Getting Started

### 1. Requirements
- Python 3.10 or higher.
- A free API key from [Groq](https://console.groq.com/).

### 2. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/yourusername/decisionos-v2.git
cd decisionos_v2
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Environment Setup
Create a `.env` file in the root directory and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Running the Application
Launch the dashboard command center:
```bash
streamlit run app_streamlit_fixed.py
```

Open your browser to `http://localhost:8501`.

---

## 🧪 Running Tests
This project includes automated tests for data preprocessing and agent orchestration. We use `pytest` for validation.

```bash
pip install pytest
pytest tests/ -v
```

---

## 📂 Project Structure

```text
decisionos_v2/
├── .streamlit/              # Streamlit config (Dark mode enforced)
├── agents/                  # Multi-agent prompt engineering logic
│   ├── data_agent.py
│   ├── analysis_agent.py
│   ├── risk_agent.py
│   └── recommendation_agent.py
├── data/                    # Kaggle standard datasets (Telco & Rossmann)
├── tests/                   # Pytest automation
├── app_streamlit_fixed.py   # Main Dashboard GUI
├── orchestrator.py          # Groq LLM Agent Orchestrator
└── presentation.html        # Interactive portfolio presentation
```

---

## 🎩 Built by
A 7th-semester major project showcasing applied Data Science, EDA, Machine Learning deployment, and AI Engineering.
