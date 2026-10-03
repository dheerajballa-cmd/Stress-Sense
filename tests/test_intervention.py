import pytest
from src.intervention.tiers import Tier
from src.intervention.engine import evaluate_state
from src.intervention.adaptive_selector import AdaptiveSelector

def test_evaluate_state():
    # Test Tier 3 (Alert)
    assert evaluate_state(pcsi_score=2.5, forecast_prob=0.9) == Tier.TIER3_ALERT
    assert evaluate_state(pcsi_score=0.1, forecast_prob=0.9) == Tier.TIER3_ALERT
    assert evaluate_state(pcsi_score=2.5, forecast_prob=0.1) == Tier.TIER3_ALERT
    
    # Test Tier 2 (Active)
    assert evaluate_state(pcsi_score=1.5, forecast_prob=0.7) == Tier.TIER2_ACTIVE
    assert evaluate_state(pcsi_score=0.1, forecast_prob=0.7) == Tier.TIER2_ACTIVE
    assert evaluate_state(pcsi_score=1.5, forecast_prob=0.1) == Tier.TIER2_ACTIVE
    
    # Test Tier 1 (Nudge)
    assert evaluate_state(pcsi_score=0.6, forecast_prob=0.1) == Tier.TIER1_NUDGE
    
    # Test Tier NONE
    assert evaluate_state(pcsi_score=0.1, forecast_prob=0.1) == Tier.NONE

def test_adaptive_selector():
    selector = AdaptiveSelector()
    user = "user_123"
    
    # Tier NONE should return empty string
    assert selector.select_intervention(user, Tier.NONE) == ""
    
    # Check that it cycles through Tier 1 messages
    # Tier 1 has 3 messages
    selected = set()
    for _ in range(3):
        msg = selector.select_intervention(user, Tier.TIER1_NUDGE)
        selected.add(msg)
        
    assert len(selected) == 3 # Should have picked all 3 unique messages
    
    # 4th pick should be a repetition but not the immediately preceding one
    last_msg = list(selected)[-1] # Wait, sets are unordered, we need to check the history logic explicitly
    
    # Reset and test the specific exclusion logic
    selector = AdaptiveSelector()
    msg1 = selector.select_intervention(user, Tier.TIER1_NUDGE)
    msg2 = selector.select_intervention(user, Tier.TIER1_NUDGE)
    msg3 = selector.select_intervention(user, Tier.TIER1_NUDGE)
    
    assert msg1 != msg2
    assert msg2 != msg3
    assert msg1 != msg3
    
    msg4 = selector.select_intervention(user, Tier.TIER1_NUDGE)
    assert msg4 != msg3 # Should not repeat the very last message
