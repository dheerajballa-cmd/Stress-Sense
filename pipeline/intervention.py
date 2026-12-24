"""
Intervention Module
===================
Maps P-CSI and forecast probability to intervention tiers and messages.

Intervention tiers (from paper):
- Tier 0: No intervention (below all thresholds)
- Tier 1 (Nudge): P-CSI_raw ≥ 16.53
- Tier 2 (Active): P-CSI_raw ≥ 27.60 OR p̂_t ≥ 0.98  
- Tier 3 (Alert): P-CSI_raw ≥ 35.79 OR p̂_t ≥ 0.98

Message selection: Random from tier-specific bank, no immediate repeat.

Usage:
    from pipeline.intervention import InterventionSelector
    
    selector = InterventionSelector()
    
    tier, message = selector.select_intervention(
        pcsi_raw=25.0,
        forecast_prob=0.75
    )
    
    print(f"Tier {tier}: {message}")
"""

import random
from typing import Tuple, Optional, Dict, List
from enum import IntEnum


class InterventionTier(IntEnum):
    """Intervention tier levels."""
    NONE = 0        # No intervention
    TIER1_NUDGE = 1  # Gentle nudge
    TIER2_ACTIVE = 2  # Active intervention
    TIER3_ALERT = 3   # Alert/urgent intervention


class InterventionSelector:
    """
    Selects intervention tier and message based on P-CSI and forecast.
    
    Thresholds (data-driven from threshold analysis):
    - Tier 1: P-CSI_raw ≥ 16.53
    - Tier 2: P-CSI_raw ≥ 27.60 OR forecast_prob ≥ 0.98
    - Tier 3: P-CSI_raw ≥ 35.79 OR forecast_prob ≥ 0.98
    """
    
    # Data-driven thresholds from 08_threshold_sensitivity_analysis.py
    DEFAULT_THRESHOLDS = {
        'pcsi_tier1': 16.53,
        'pcsi_tier2': 27.60,
        'pcsi_tier3': 35.79,
        'forecast_tier2': 0.98,
        'forecast_tier3': 0.98
    }
    
    # Message banks per tier
    DEFAULT_MESSAGES = {
        InterventionTier.TIER1_NUDGE: [
            "Consider taking a brief pause to reset your focus.",
            "A short breathing exercise might help maintain your calm.",
            "It may be a good time for a quick stretch or movement break."
        ],
        InterventionTier.TIER2_ACTIVE: [
            "Your stress levels are elevated. Consider taking a 5-minute break.",
            "Try the 4-7-8 breathing technique: inhale 4s, hold 7s, exhale 8s.",
            "Step away from your screen and take a brief walk if possible."
        ],
        InterventionTier.TIER3_ALERT: [
            "High stress detected. Please take immediate action to reduce stress.",
            "Alert: Consider stopping current activity and engaging in relaxation."
        ]
    }
    
    def __init__(self, 
                 thresholds: Optional[Dict[str, float]] = None,
                 messages: Optional[Dict[InterventionTier, List[str]]] = None,
                 prevent_repeat: bool = True):
        """
        Initialize intervention selector.
        
        Args:
            thresholds: Custom threshold configuration (uses defaults if None)
            messages: Custom message banks (uses defaults if None)
            prevent_repeat: Whether to prevent immediate message repetition
        """
        self.thresholds = thresholds or self.DEFAULT_THRESHOLDS.copy()
        self.messages = messages or self.DEFAULT_MESSAGES.copy()
        self.prevent_repeat = prevent_repeat
        
        # Track last message per tier
        self.last_messages: Dict[InterventionTier, Optional[str]] = {
            tier: None for tier in InterventionTier
        }
        
        # Statistics
        self.interventions_triggered = 0
        self.tier_counts = {tier: 0 for tier in InterventionTier}
    
    def select_intervention(self, pcsi_raw: float, 
                          forecast_prob: float) -> Tuple[InterventionTier, Optional[str]]:
        """
        Select intervention tier and message.
        
        Args:
            pcsi_raw: Raw P-CSI score (unnormalized)
            forecast_prob: Forecast probability p̂_t
            
        Returns:
            Tuple of (tier, message)
            - tier: InterventionTier enum value
            - message: Intervention message string or None for Tier 0
        """
        # Determine tier based on thresholds
        tier = self._determine_tier(pcsi_raw, forecast_prob)
        
        # Select message
        message = None
        if tier != InterventionTier.NONE:
            message = self._select_message(tier)
            self.interventions_triggered += 1
        
        # Update statistics
        self.tier_counts[tier] += 1
        
        return tier, message
    
    def _determine_tier(self, pcsi_raw: float, forecast_prob: float) -> InterventionTier:
        """
        Determine intervention tier based on thresholds.
        
        Logic (from paper):
        - Tier 3: P-CSI_raw ≥ 35.79 OR forecast_prob ≥ 0.98
        - Tier 2: P-CSI_raw ≥ 27.60 OR forecast_prob ≥ 0.98  
        - Tier 1: P-CSI_raw ≥ 16.53
        - Tier 0: Below all thresholds
        
        Args:
            pcsi_raw: Raw P-CSI score
            forecast_prob: Forecast probability
            
        Returns:
            InterventionTier enum value
        """
        # Check Tier 3 (highest priority)
        if (pcsi_raw >= self.thresholds['pcsi_tier3'] or 
            forecast_prob >= self.thresholds['forecast_tier3']):
            return InterventionTier.TIER3_ALERT
        
        # Check Tier 2
        if (pcsi_raw >= self.thresholds['pcsi_tier2'] or 
            forecast_prob >= self.thresholds['forecast_tier2']):
            return InterventionTier.TIER2_ACTIVE
        
        # Check Tier 1
        if pcsi_raw >= self.thresholds['pcsi_tier1']:
            return InterventionTier.TIER1_NUDGE
        
        # No intervention needed
        return InterventionTier.NONE
    
    def _select_message(self, tier: InterventionTier) -> str:
        """
        Select message from tier-specific bank.
        
        Randomly selects from available messages, avoiding immediate repeat
        if prevent_repeat is True.
        
        Args:
            tier: Intervention tier
            
        Returns:
            Message string
        """
        if tier not in self.messages or not self.messages[tier]:
            return f"Tier {tier.value} intervention recommended."
        
        available_messages = self.messages[tier].copy()
        
        # Avoid repeating last message if possible
        if self.prevent_repeat and self.last_messages[tier] is not None:
            if self.last_messages[tier] in available_messages and len(available_messages) > 1:
                available_messages.remove(self.last_messages[tier])
        
        # Select random message
        message = random.choice(available_messages)
        
        # Track for repeat prevention
        self.last_messages[tier] = message
        
        return message
    
    def get_tier_distribution(self) -> Dict[str, float]:
        """
        Get distribution of interventions across tiers.
        
        Returns:
            Dictionary with tier percentages
        """
        total = sum(self.tier_counts.values())
        if total == 0:
            return {f'tier_{tier.value}': 0.0 for tier in InterventionTier}
        
        return {
            f'tier_{tier.value}': 100.0 * count / total
            for tier, count in self.tier_counts.items()
        }
    
    def get_stats(self) -> Dict[str, any]:
        """Get intervention statistics."""
        return {
            'interventions_triggered': self.interventions_triggered,
            'tier_counts': {f'tier_{tier.value}': count 
                           for tier, count in self.tier_counts.items()},
            'tier_distribution': self.get_tier_distribution(),
            'thresholds': self.thresholds,
            'prevent_repeat': self.prevent_repeat
        }
    
    def reset(self):
        """Reset statistics and last message tracking."""
        self.interventions_triggered = 0
        self.tier_counts = {tier: 0 for tier in InterventionTier}
        self.last_messages = {tier: None for tier in InterventionTier}


class InterventionLogger:
    """
    Logs intervention events for analysis and reporting.
    
    Useful for field validation and dashboard visualization.
    """
    
    def __init__(self):
        self.events: List[Dict[str, any]] = []
    
    def log_intervention(self, 
                        timestamp_ms: int,
                        tier: InterventionTier,
                        message: Optional[str],
                        pcsi_raw: float,
                        forecast_prob: float,
                        stress_class: Optional[int] = None,
                        subject_id: Optional[str] = None):
        """
        Log an intervention event.
        
        Args:
            timestamp_ms: Timestamp in milliseconds
            tier: Intervention tier
            message: Intervention message
            pcsi_raw: Raw P-CSI score
            forecast_prob: Forecast probability
            stress_class: Predicted stress class (optional)
            subject_id: Subject identifier (optional)
        """
        event = {
            'timestamp_ms': timestamp_ms,
            'tier': tier.value,
            'tier_name': tier.name,
            'message': message,
            'pcsi_raw': pcsi_raw,
            'forecast_prob': forecast_prob,
            'stress_class': stress_class,
            'subject_id': subject_id
        }
        
        self.events.append(event)
    
    def get_events(self) -> List[Dict[str, any]]:
        """Get all logged events."""
        return self.events.copy()
    
    def get_summary(self) -> Dict[str, any]:
        """Get summary statistics of logged interventions."""
        if not self.events:
            return {
                'total_events': 0,
                'tier_counts': {},
                'intervention_rate': 0.0
            }
        
        tier_counts = {}
        for event in self.events:
            tier = event['tier']
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
        
        interventions = sum(count for tier, count in tier_counts.items() if tier > 0)
        
        return {
            'total_events': len(self.events),
            'tier_counts': tier_counts,
            'intervention_rate': interventions / len(self.events),
            'interventions_triggered': interventions
        }
    
    def clear(self):
        """Clear logged events."""
        self.events.clear()


if __name__ == '__main__':
    # Demo usage
    print("Intervention Selector Demo")
    print("=" * 60)
    
    # Create selector
    selector = InterventionSelector()
    
    print(f"Configuration:")
    print(f"  Thresholds: {selector.thresholds}")
    print(f"  Messages per tier:")
    for tier, messages in selector.messages.items():
        print(f"    {tier.name}: {len(messages)} messages")
    print()
    
    # Simulate stress progression
    print("Simulating stress progression:")
    
    test_cases = [
        (10.0, 0.3, "Baseline"),
        (18.0, 0.4, "Mild elevation (Tier 1 threshold crossed)"),
        (28.0, 0.5, "Moderate elevation (Tier 2 threshold crossed)"),
        (36.0, 0.6, "High elevation (Tier 3 threshold crossed)"),
        (25.0, 0.99, "Moderate P-CSI but high forecast (Tier 2 via forecast)"),
    ]
    
    logger = InterventionLogger()
    
    for i, (pcsi_raw, forecast_prob, description) in enumerate(test_cases):
        tier, message = selector.select_intervention(pcsi_raw, forecast_prob)
        
        print(f"\nCase {i+1}: {description}")
        print(f"  P-CSI raw: {pcsi_raw:.2f}")
        print(f"  Forecast prob: {forecast_prob:.2f}")
        print(f"  Tier: {tier.name}")
        if message:
            print(f"  Message: \"{message}\"")
        
        # Log event
        logger.log_intervention(
            timestamp_ms=i * 15000,
            tier=tier,
            message=message,
            pcsi_raw=pcsi_raw,
            forecast_prob=forecast_prob,
            stress_class=1 if pcsi_raw > 20 else 0,
            subject_id='S01'
        )
    
    # Show statistics
    print(f"\n" + "=" * 60)
    print("Statistics:")
    stats = selector.get_stats()
    print(f"  Total interventions: {stats['interventions_triggered']}")
    print(f"  Tier distribution:")
    for tier_name, pct in stats['tier_distribution'].items():
        print(f"    {tier_name}: {pct:.1f}%")
    
    # Show logged events summary
    print(f"\nLogged Events Summary:")
    log_summary = logger.get_summary()
    print(f"  Total events: {log_summary['total_events']}")
    print(f"  Intervention rate: {log_summary['intervention_rate']:.1%}")
    print(f"  Tier counts: {log_summary['tier_counts']}")
    
    # Test message variety (no repeats)
    print(f"\n" + "=" * 60)
    print("Testing message variety (Tier 1, 5 times):")
    for i in range(5):
        tier, message = selector.select_intervention(pcsi_raw=18.0, forecast_prob=0.4)
        print(f"  {i+1}. {message}")
