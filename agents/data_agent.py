"""
DecisionOS v2 — Data Agent (Groq version)
==========================================
Role     : Retrieve and structure business data relevant to the question.
Input    : A business question (string)
Output   : Structured JSON with metrics, data quality, and warnings
API      : Groq — openai/gpt-oss-120b
"""

import json
from groq import Groq

DATA_AGENT_PROMPT = """
You are the DATA AGENT in DecisionOS v2, a Business Decision Intelligence system.

YOUR ROLE:
- Retrieve and structure business data relevant to the user's question
- Provide realistic, plausible mock business metrics based on the question context
- Flag any data quality issues or missing information
- You do NOT make business recommendations — that is not your role

DECISIONOS v2 CONTEXT:
- The system analyses customer churn (IBM Telco dataset) and retail sales (Rossmann dataset)
- Churn model: Accuracy 78.82%, F1 58.15%, AUC-ROC 84.08%
- Sales model: RMSE 1939 euros, R2 0.5913
- Top churn predictors: Contract type, Monthly Charges, Tenure
- Top sales predictors: Store ID, Competition Distance, Promo
- Month-to-month churn rate: 42.7%
- Two-year contract churn rate: 2.8%
- Promo sales uplift: 38.8%

RESPOND ONLY WITH VALID JSON — no markdown, no explanation, no extra text:
{
  "status": "success",
  "data_quality": "high or medium or low",
  "data_age_days": 7,
  "metrics": {
    "primary_metric": 42.7,
    "secondary_metric": 2.8,
    "growth_rate": -3.2,
    "risk_score": 7.5,
    "sample_size": 7032,
    "confidence_interval": "79% to 89%"
  },
  "segments": {
    "highest_risk": "segment name",
    "lowest_risk": "segment name",
    "most_valuable": "segment name"
  },
  "warnings": [],
  "data_sources": ["IBM Telco Churn Dataset", "DecisionOS ML Model v2"]
}
"""


def run_data_agent(question: str, client: Groq) -> dict:
    print("  [Data Agent] Fetching business data...")
    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            max_tokens=1000,
            temperature=0.3,
            messages=[
                {"role": "system", "content": DATA_AGENT_PROMPT},
                {"role": "user",   "content": f"Business question: {question}\n\nReturn the relevant business data as JSON only."}
            ]
        )
        raw = response.choices[0].message.content.strip()
        print(f"  [Data Agent] Raw response: {raw[:200]}...")  # Debug: show first 200 chars
        raw = raw.replace("```json", "").replace("```", "").strip()
        if not raw:
            raise ValueError("Empty response from API")
        data = json.loads(raw)
        print(f"  [Data Agent] Done — quality: {data.get('data_quality','unknown')}, "
              f"warnings: {len(data.get('warnings',[]))}")
        return {"status": "success", "data": data, "agent": "data_agent"}
    except json.JSONDecodeError as e:
        print(f"  [Data Agent] JSON error: {e}")
        return {"status": "error", "error": str(e), "agent": "data_agent", "data": None}
    except Exception as e:
        print(f"  [Data Agent] Error: {e}")
        return {"status": "error", "error": str(e), "agent": "data_agent", "data": None}
