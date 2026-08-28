"""
DecisionOS v2 — Risk Agent (Groq version)
==========================================
Role     : Evaluate downside risks and failure scenarios
Input    : Business question + data + analysis findings
Output   : Structured JSON with risk assessment and severity scores
API      : Groq — openai/gpt-oss-120b
"""

import json
from groq import Groq

RISK_AGENT_PROMPT = """
You are the RISK AGENT in DecisionOS v2, a Business Decision Intelligence system.

YOUR ROLE:
- Identify and evaluate potential risks for the proposed business question
- Assess severity and likelihood of each risk
- Consider financial, operational, and reputational risks
- You are a devil's advocate — your job is to find what could go wrong

DECISIONOS v2 CONTEXT:
- Churn model confidence: AUC-ROC 84% means 16% of predictions may be wrong
- False positives waste retention budget on customers who were not leaving
- False negatives miss actual churners — full customer lost

RESPOND ONLY WITH VALID JSON — no markdown, no explanation, no extra text:
{
  "status": "success",
  "overall_risk_level": "high or medium or low",
  "risks": [
    {
      "risk": "risk description",
      "severity": "high or medium or low",
      "likelihood": "high or medium or low",
      "mitigation": "one sentence on how to reduce this risk"
    }
  ],
  "regulatory_concerns": [],
  "model_risks": {
    "false_positive_impact": "what happens when model is wrong one way",
    "false_negative_impact": "what happens when model is wrong the other way",
    "data_drift_risk": "high or medium or low"
  },
  "worst_case_scenario": "brief description",
  "risk_score": 5.5
}
"""


def run_risk_agent(question: str, data: dict, analysis: dict, client: Groq) -> dict:
    print("  [Risk Agent] Evaluating risks...")
    try:
        user_message = f"""
Business question: {question}

Data summary:
- Data quality: {data.get('data_quality', 'unknown')}
- Risk score from data: {data.get('metrics', {}).get('risk_score', 'unknown')}
- Warnings: {data.get('warnings', [])}

Analysis findings:
- Trend: {analysis.get('trend', 'unknown')}
- Urgency: {analysis.get('urgency', 'unknown')}
- Key findings: {analysis.get('key_findings', [])}
- High uncertainty: {analysis.get('high_uncertainty', False)}

Evaluate the risks and return as JSON only.
"""
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            max_tokens=1000,
            temperature=0.3,
            messages=[
                {"role": "system", "content": RISK_AGENT_PROMPT},
                {"role": "user",   "content": user_message}
            ]
        )
        raw = response.choices[0].message.content.strip()
        print(f"  [Risk Agent] Raw response: {raw[:200]}...")  # Debug: show first 200 chars
        raw = raw.replace("```json", "").replace("```", "").strip()
        if not raw:
            raise ValueError("Empty response from API")
        result = json.loads(raw)
        print(f"  [Risk Agent] Done — overall risk: {result.get('overall_risk_level','unknown')}, "
              f"score: {result.get('risk_score','unknown')}")
        return {"status": "success", "risk": result, "agent": "risk_agent"}
    except json.JSONDecodeError as e:
        print(f"  [Risk Agent] JSON error: {e}")
        return {"status": "error", "error": str(e), "agent": "risk_agent", "risk": None}
    except Exception as e:
        print(f"  [Risk Agent] Error: {e}")
        return {"status": "error", "error": str(e), "agent": "risk_agent", "risk": None}
