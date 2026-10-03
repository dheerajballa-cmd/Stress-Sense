from enum import Enum
from typing import List, Dict

class Tier(Enum):
    NONE = 0
    TIER1_NUDGE = 1
    TIER2_ACTIVE = 2
    TIER3_ALERT = 3

TIER_MESSAGES: Dict[Tier, List[str]] = {
    Tier.NONE: [],
    Tier.TIER1_NUDGE: [
        "Take a moment to check your posture and take a deep breath.",
        "How are you feeling right now? A quick stretch might help.",
        "Remember to stay hydrated and take brief micro-breaks."
    ],
    Tier.TIER2_ACTIVE: [
        "Your stress levels seem to be rising. Let's do a 1-minute box breathing exercise.",
        "Consider stepping away from your desk for a 5-minute walk.",
        "Please try a quick mindfulness exercise to reset your focus."
    ],
    Tier.TIER3_ALERT: [
        "High stress detected. Please disengage from your current task and rest.",
        "Your physiological markers indicate significant stress. We recommend contacting a clinician or taking a long break immediately."
    ]
}
