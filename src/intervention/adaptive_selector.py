import random
from typing import Dict, List
from src.intervention.tiers import Tier, TIER_MESSAGES

class AdaptiveSelector:
    """
    Tracks user intervention history to provide varied messages and avoid habituation.
    """
    def __init__(self):
        # Maps user_id -> {tier -> list of recent message indices}
        self.history: Dict[str, Dict[Tier, List[int]]] = {}
        
    def select_intervention(self, user_id: str, tier: Tier) -> str:
        """
        Selects an appropriate message for the user based on their history.
        """
        if tier == Tier.NONE:
            return ""
            
        messages = TIER_MESSAGES.get(tier, [])
        if not messages:
            return ""
            
        if user_id not in self.history:
            self.history[user_id] = {t: [] for t in Tier}
            
        recent = self.history[user_id][tier]
        
        # Available indices are those not recently used
        # If all messages have been used recently, clear the history for this tier
        if len(recent) >= len(messages) and len(messages) > 1:
            # Keep only the very last message to not repeat it immediately
            recent = [recent[-1]] if recent else []
            self.history[user_id][tier] = recent
            
        available_indices = [i for i in range(len(messages)) if i not in recent]
        
        if not available_indices: # Fallback if only 1 message exists
            available_indices = [0]
            
        selected_idx = random.choice(available_indices)
        
        # Update history
        self.history[user_id][tier].append(selected_idx)
        
        return messages[selected_idx]
