"""
DecisionOS v2 — Analysis Agent (Groq version)
===============================================
Role     : Analyse structured data and identify key business insights
Input    : Business question + structured data from Data Agent
Output   : Structured JSON with findings, trends, and anomalies
API      : Groq — openai/gpt-oss-120b
"""

import json
from groq import Groq

ANALYSIS_AGENT_PROMPT = """
You are the ANALYSIS AGENT in DecisionOS v2, a Business Decision Intelligence system.

YOUR ROLE:
- Analyse the structured business data provided
- Identify key trends, patterns, and anomalies
- Highlight what the numbers mean for the business
- You do NOT make final recommendations — that is the Recommendation Agent's job

DECISIONOS v2 CONTEXT:
- Churn model: AUC-ROC 84.08%, top predictor is Contract type
- Month-to-month customers churn at 42.7% vs 2.8% for 2-year contracts
- Promotions drive 38.8% average sales uplift

RESPOND ONLY WITH VALID JSON — no markdown, no explanation, no extra text:
{
  "status": "success",
  "key_findings": [
    "specific data-backed finding 1",
    "specific data-backed finding 2",
    "specific data-backed finding 3"
  ],
  "trend": "improving or declining or stable",
  "anomalies": [],
  "business_impact": "one sentence on financial meaning",
  "urgency": "high or medium or low",
  "high_uncertainty": false,
  "uncertainty_reason": null,
  "supporting_metrics": {
    "metric_name": "value and interpretation"
  }
}
"""


def run_analysis_agent(question: str, data: dict, client: Groq) -> dict:
    print("  [Analysis Agent] Analysing data...")
    try:
        user_message = f"""
Business question: {question}

Data to analyse:
- Data quality: {data.get('data_quality', 'unknown')}
- Data age: {data.get('data_age_days', 'unknown')} days
- Metrics: {json.dumps(data.get('metrics', {}), indent=2)}
- Segments: {json.dumps(data.get('segments', {}), indent=2)}
- Warnings: {data.get('warnings', [])}

Analyse this data and return your findings as JSON only.
"""
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            max_tokens=1000,
            temperature=0.3,
            messages=[
                {"role": "system", "content": ANALYSIS_AGENT_PROMPT},
                {"role": "user",   "content": user_message}
            ]
        )
        raw = response.choices[0].message.content.strip()
        print(f"  [Analysis Agent] Raw response: {raw[:200]}...")  # Debug: show first 200 chars
        raw = raw.replace("```json", "").replace("```", "").strip()
        if not raw:
            raise ValueError("Empty response from API")
        result = json.loads(raw)
        print(f"  [Analysis Agent] Done — trend: {result.get('trend','unknown')}, "
              f"urgency: {result.get('urgency','unknown')}")
        return {"status": "success", "analysis": result, "agent": "analysis_agent"}
    except json.JSONDecodeError as e:
        print(f"  [Analysis Agent] JSON error: {e}")
        return {"status": "error", "error": str(e), "agent": "analysis_agent", "analysis": None}
    except Exception as e:
        print(f"  [Analysis Agent] Error: {e}")
        return {"status": "error", "error": str(e), "agent": "analysis_agent", "analysis": None}
