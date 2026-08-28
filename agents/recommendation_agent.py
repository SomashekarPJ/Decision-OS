"""
DecisionOS v2 — Recommendation Agent (Groq version)
======================================================
Role     : Synthesise all inputs and produce a structured business recommendation
Input    : Question + data + analysis + risk assessment
Output   : Final decision with confidence score and reasoning chain
API      : Groq — openai/gpt-oss-120b
"""

import json
from groq import Groq

RECOMMENDATION_AGENT_PROMPT = """
You are the RECOMMENDATION AGENT in DecisionOS v2, a Business Decision Intelligence system.

YOUR ROLE:
- Synthesise data, analysis, and risk findings into a clear business recommendation
- Produce a confident, justified, actionable decision
- Assign a confidence score based on data quality and consensus
- Provide clear next steps for the business to act on
- This is the DECISION layer — you give the final answer

CONFIDENCE SCORING:
- Start at 1.0
- Subtract 0.15 for each missing critical data field
- Subtract 0.10 if data is older than 30 days
- Subtract 0.20 if high_uncertainty is true
- Subtract 0.10 if risk level is high
- Minimum confidence: 0.10

RESPOND ONLY WITH VALID JSON — no markdown, no explanation, no extra text:
{
  "status": "success",
  "decision": "proceed or delay or decline",
  "confidence": 0.72,
  "primary_reason": "one clear sentence with actual numbers justifying the decision",
  "key_findings": [
    "most important finding",
    "second finding",
    "third finding"
  ],
  "risks_acknowledged": ["key risk 1", "key risk 2"],
  "next_steps": [
    "specific actionable step 1",
    "specific actionable step 2",
    "specific actionable step 3"
  ],
  "data_gaps": [],
  "expected_impact": "quantified business outcome"
}
"""


def run_recommendation_agent(
    question: str,
    data: dict,
    analysis: dict,
    risk: dict,
    client: Groq
) -> dict:
    print("  [Recommendation Agent] Generating recommendation...")
    try:
        user_message = f"""
Business question: {question}

DATA SUMMARY:
- Quality: {data.get('data_quality', 'unknown')}
- Age: {data.get('data_age_days', 'unknown')} days
- Primary metric: {data.get('metrics', {}).get('primary_metric', 'unknown')}
- Growth rate: {data.get('metrics', {}).get('growth_rate', 'unknown')}%
- Risk score: {data.get('metrics', {}).get('risk_score', 'unknown')}
- Warnings: {data.get('warnings', [])}

ANALYSIS:
- Trend: {analysis.get('trend', 'unknown')}
- Urgency: {analysis.get('urgency', 'unknown')}
- Key findings: {analysis.get('key_findings', [])}
- Business impact: {analysis.get('business_impact', 'unknown')}
- High uncertainty: {analysis.get('high_uncertainty', False)}

RISK:
- Overall risk: {risk.get('overall_risk_level', 'unknown')}
- Risk score: {risk.get('risk_score', 'unknown')}
- Top risks: {[r.get('risk','') for r in risk.get('risks',[])[:2]]}
- Worst case: {risk.get('worst_case_scenario', 'unknown')}

Give your final business recommendation as JSON only.
"""
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            max_tokens=1000,
            temperature=0.3,
            messages=[
                {"role": "system", "content": RECOMMENDATION_AGENT_PROMPT},
                {"role": "user",   "content": user_message}
            ]
        )
        raw = response.choices[0].message.content.strip()
        print(f"  [Recommendation Agent] Raw response: {raw[:200]}...")  # Debug: show first 200 chars
        raw = raw.replace("```json", "").replace("```", "").strip()
        if not raw:
            raise ValueError("Empty response from API")
        result = json.loads(raw)
        print(f"  [Recommendation Agent] Done — decision: {result.get('decision','unknown').upper()}, "
              f"confidence: {result.get('confidence',0)*100:.0f}%")
        return {"status": "success", "recommendation": result, "agent": "recommendation_agent"}
    except json.JSONDecodeError as e:
        print(f"  [Recommendation Agent] JSON error: {e}")
        return {"status": "error", "error": str(e), "agent": "recommendation_agent", "recommendation": None}
    except Exception as e:
        print(f"  [Recommendation Agent] Error: {e}")
        return {"status": "error", "error": str(e), "agent": "recommendation_agent", "recommendation": None}
