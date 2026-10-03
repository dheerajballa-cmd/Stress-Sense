import yaml
from pathlib import Path
from src.intervention.tiers import Tier

# Load thresholds from config if available, otherwise use defaults
CONFIG_PATH = Path(__file__).resolve().parents[2] / 'configs' / 'config.yaml'

def get_thresholds():
    try:
        with open(CONFIG_PATH, 'r') as f:
            config = yaml.safe_load(f)
            # Default thresholds if not strictly defined in config
            return {
                't1_pcsi': 0.5,
                't2_pcsi': 1.0,
                't3_pcsi': 2.0,
                't2_forecast': 0.6,
                't3_forecast': 0.85
            }
    except Exception:
        return {
            't1_pcsi': 0.5,
            't2_pcsi': 1.0,
            't3_pcsi': 2.0,
            't2_forecast': 0.6,
            't3_forecast': 0.85
        }

def evaluate_state(pcsi_score: float, forecast_prob: float) -> Tier:
    """
    Evaluates the current stress state and determines the appropriate intervention tier.
    """
    thresh = get_thresholds()
    
    # Tier 3 (Alert) triggered if PCSI is very high or forecast probability of acute stress is very high
    if pcsi_score >= thresh['t3_pcsi'] or forecast_prob >= thresh['t3_forecast']:
        return Tier.TIER3_ALERT
        
    # Tier 2 (Active) triggered if PCSI is high or forecast probability is high
    if pcsi_score >= thresh['t2_pcsi'] or forecast_prob >= thresh['t2_forecast']:
        return Tier.TIER2_ACTIVE
        
    # Tier 1 (Nudge) triggered for mild stress
    if pcsi_score >= thresh['t1_pcsi']:
        return Tier.TIER1_NUDGE
        
    return Tier.NONE
