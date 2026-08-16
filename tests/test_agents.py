import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

# Ensure project root is in path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from orchestrator import run_orchestrator

@pytest.fixture
def mock_client():
    return MagicMock()

@patch('orchestrator.run_data_agent')
@patch('orchestrator.run_analysis_agent')
@patch('orchestrator.run_risk_agent')
@patch('orchestrator.run_recommendation_agent')
def test_orchestrator_success_pipeline(mock_rec, mock_risk, mock_analysis, mock_data, mock_client):
    """Test that the orchestrator correctly pieces together successful agent outputs."""
    
    # Mock Data Agent
    mock_data.return_value = {
        "status": "success",
        "data": {
            "data_quality": "High",
            "data_age_days": 1
        }
    }
    
    # Mock Analysis Agent
    mock_analysis.return_value = {
        "status": "success",
        "analysis": {
            "trend": "Positive",
            "urgency": "High"
        }
    }
    
    # Mock Risk Agent
    mock_risk.return_value = {
        "status": "success",
        "risk": {
            "overall_risk_level": "Low",
            "risk_score": 2.5,
            "risks": [{"risk": "Minor seasonal dip expected in Q3"}]
        }
    }
    
    # Mock Recommendation Agent
    mock_rec.return_value = {
        "status": "success",
        "recommendation": {
            "decision": "PROCEED",
            "confidence": 0.85,
            "primary_reason": "Data indicates strong upside with minimal risk.",
            "key_findings": ["Sales up 12%"],
            "next_steps": ["Execute plan"]
        }
    }

    # Run orchestrator
    result = run_orchestrator("Should we launch?", "dummy_api_key")

    # Assert final structure
    assert result["status"] == "success"
    assert result["decision"] == "PROCEED"
    assert result["confidence"] == 0.85
    assert result["confidence_pct"] == "85%"
    assert result["risk_level"] == "Low"
    assert result["trend"] == "Positive"
    assert len(result["reasoning_chain"]) == 4
    
    # Verify chain states
    for step in result["reasoning_chain"]:
        assert step["status"] == "success"

@patch('orchestrator.run_data_agent')
def test_orchestrator_early_failure(mock_data, mock_client):
    """Test that the orchestrator aborts early if the first agent fails."""
    
    # Mock Data Agent failing
    mock_data.return_value = {
        "status": "error",
        "error": "Failed to connect to database"
    }
    
    result = run_orchestrator("Should we launch?", "dummy_api_key")
    
    assert result["status"] == "error"
    assert result["reason"] == "Data Agent failed"
    # Chain should only contain the first agent that failed
    assert len(result["reasoning_chain"]) == 1
    assert result["reasoning_chain"][0]["status"] == "error"

@patch('orchestrator.run_data_agent')
@patch('orchestrator.run_analysis_agent')
@patch('orchestrator.run_risk_agent')
@patch('orchestrator.run_recommendation_agent')
def test_orchestrator_risk_failure_fallback(mock_rec, mock_risk, mock_analysis, mock_data, mock_client):
    """Test that the orchestrator falls back to default risk if risk agent fails but others succeed."""
    
    mock_data.return_value = {"status": "success", "data": {}}
    mock_analysis.return_value = {"status": "success", "analysis": {}}
    
    # Risk agent fails
    mock_risk.return_value = {"status": "error", "error": "Groq API timeout"}
    
    mock_rec.return_value = {
        "status": "success",
        "recommendation": {
            "decision": "DELAY",
            "confidence": 0.45
        }
    }
    
    result = run_orchestrator("Should we launch?", "dummy_api_key")
    
    # Pipeline should still succeed! We have error handling for Risk agent
    assert result["status"] == "success"
    assert result["risk_level"] == "medium" # Fallback value
    assert result["needs_human_review"] is True # Confidence < 0.6
