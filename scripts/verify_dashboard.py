"""
Dashboard Verification Script
=============================

Manual checklist script for verifying dashboard functionality.

This script walks through key dashboard features and validates they work correctly.

Usage:
    python scripts/verify_dashboard.py

Author: StressSense-360 Team
Date: 2024-11-26
"""

import sys
from pathlib import Path
from datetime import datetime
import json

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


class DashboardVerifier:
    """Interactive dashboard verification."""
    
    def __init__(self):
        self.checks = []
        self.passed = 0
        self.failed = 0
    
    def print_header(self, title: str):
        """Print section header."""
        print("\n" + "=" * 70)
        print(f"  {title}")
        print("=" * 70)
    
    def ask_check(self, question: str) -> bool:
        """Ask user to verify a feature."""
        while True:
            response = input(f"\n{question} (y/n): ").strip().lower()
            if response in ['y', 'yes']:
                self.passed += 1
                self.checks.append((question, True))
                print("  ✅ PASS")
                return True
            elif response in ['n', 'no']:
                self.failed += 1
                self.checks.append((question, False))
                print("  ❌ FAIL")
                return False
            else:
                print("  Please answer 'y' or 'n'")
    
    def info(self, message: str):
        """Print info message."""
        print(f"\n💡 {message}")
    
    def instruction(self, message: str):
        """Print instruction."""
        print(f"\n📝 {message}")
    
    def wait_for_enter(self):
        """Wait for user to press Enter."""
        input("\nPress Enter to continue...")
    
    def print_summary(self):
        """Print verification summary."""
        self.print_header("VERIFICATION SUMMARY")
        
        total = self.passed + self.failed
        
        print(f"\n✅ Passed: {self.passed}/{total}")
        print(f"❌ Failed: {self.failed}/{total}")
        
        if self.failed > 0:
            print("\n⚠️  Failed Checks:")
            for question, passed in self.checks:
                if not passed:
                    print(f"  • {question}")
        
        print(f"\n{'🎉 ALL CHECKS PASSED!' if self.failed == 0 else '⚠️  Some checks failed.'}")
        
        # Save report
        report_path = PROJECT_ROOT / "output" / "dashboard_verification_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "total_checks": total,
            "passed": self.passed,
            "failed": self.failed,
            "checks": [
                {"question": q, "passed": p}
                for q, p in self.checks
            ]
        }
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n📄 Report saved to: {report_path}")


def verify_demo_mode(verifier: DashboardVerifier):
    """Verify demo mode functionality."""
    verifier.print_header("DEMO MODE VERIFICATION")
    
    verifier.instruction("Launch the dashboard: streamlit run dashboard/app.py")
    verifier.wait_for_enter()
    
    verifier.ask_check("Does the dashboard open in your browser?")
    verifier.ask_check("Is 'Demo' mode selected by default in the sidebar?")
    verifier.ask_check("Does the demo data load automatically?")
    verifier.ask_check("Can you click '🚀 Run Pipeline' without errors?")
    verifier.ask_check("Do all 4 panels render correctly (Raw Signals, Features/Model, P-CSI, Metrics)?")
    verifier.ask_check("Can you interact with the charts (zoom, pan, hover)?")


def verify_csv_upload(verifier: DashboardVerifier):
    """Verify CSV upload functionality."""
    verifier.print_header("CSV UPLOAD VERIFICATION")
    
    verifier.instruction("Switch to 'Load CSV' mode in the sidebar")
    verifier.wait_for_enter()
    
    verifier.ask_check("Can you see available CSV files in the dropdown?")
    verifier.ask_check("Can you select a CSV file?")
    verifier.ask_check("Does 'Load Selected File' button work?")
    verifier.ask_check("Does the pipeline run successfully on the uploaded data?")


def verify_live_mode_ui(verifier: DashboardVerifier):
    """Verify live mode UI (without actual glove)."""
    verifier.print_header("LIVE MODE UI VERIFICATION")
    
    verifier.instruction("Launch dashboard v2: streamlit run dashboard/app_v2.py")
    verifier.wait_for_enter()
    
    verifier.instruction("Switch to 'Live Mode' in the sidebar")
    verifier.wait_for_enter()
    
    verifier.ask_check("Do you see 'Session Controls' in the sidebar?")
    verifier.ask_check("Can you enter a Subject ID?")
    verifier.ask_check("Does the '▶️ Start Session' button appear?")
    
    verifier.instruction("Click 'Start Session'")
    verifier.wait_for_enter()
    
    verifier.ask_check("Does the session start successfully?")
    verifier.ask_check("Do you see a 'Session Active' indicator with live pulse animation?")
    verifier.ask_check("Can you see phase marker dropdown (baseline, cognitive_stress, etc.)?")
    verifier.ask_check("Does the '📍 Add Marker' button work?")
    
    verifier.instruction("Add a phase marker")
    verifier.wait_for_enter()
    
    verifier.ask_check("Did the phase marker get added successfully?")
    
    verifier.instruction("Click '⏹️ Stop Session'")
    verifier.wait_for_enter()
    
    verifier.ask_check("Does the session stop successfully?")


def verify_field_validation_tab(verifier: DashboardVerifier):
    """Verify field validation summary tab."""
    verifier.print_header("FIELD VALIDATION TAB VERIFICATION")
    
    verifier.instruction("Go to the '🔬 Field Validation' tab (in app_v2.py)")
    verifier.wait_for_enter()
    
    verifier.ask_check("Can you see the Field Validation Summary section?")
    verifier.ask_check("Can you select a completed session?")
    verifier.ask_check("Does the Signal Quality Report display (Total Records, Valid %, Dropouts, Sampling)?")
    verifier.ask_check("Can you see Per-Phase Signal Comparison box plots?")
    verifier.ask_check("Does the Phase Statistics table appear?")


def verify_export_functionality(verifier: DashboardVerifier):
    """Verify export functionality."""
    verifier.print_header("EXPORT FUNCTIONALITY VERIFICATION")
    
    verifier.instruction("In the Field Validation tab, click '📥 Export Field Report'")
    verifier.wait_for_enter()
    
    verifier.ask_check("Does the export complete without errors?")
    verifier.ask_check("Can you find the exported report in output/field_report/?")
    verifier.ask_check("Does the report folder contain PNG files?")
    verifier.ask_check("Does the report folder contain HTML files?")
    verifier.ask_check("Does the report folder contain metrics.json?")
    verifier.ask_check("Does the report folder contain REPORT.md?")


def verify_ground_truth_toggle(verifier: DashboardVerifier):
    """Verify ground truth toggle framework."""
    verifier.print_header("GROUND TRUTH TOGGLE VERIFICATION")
    
    verifier.info("Note: Full ground truth implementation deferred to field validation")
    verifier.info("Verifying that framework is in place")
    
    verifier.ask_check("Does the Metrics panel show 'Confusion Matrix (Coming in field validation)'?")
    verifier.ask_check("Is there a placeholder for accuracy/F1 metrics with ground truth?")


def verify_visual_quality(verifier: DashboardVerifier):
    """Verify visual quality and styling."""
    verifier.print_header("VISUAL QUALITY VERIFICATION")
    
    verifier.ask_check("Are intervention cards color-coded by tier (yellow/orange/red)?")
    verifier.ask_check("Do stress classification bars show correct colors?")
    verifier.ask_check("Are threshold lines visible on P-CSI plot?")
    verifier.ask_check("Is the layout responsive and readable?")
    verifier.ask_check("Do charts render smoothly without lag?")


def verify_error_handling(verifier: DashboardVerifier):
    """Verify error handling."""
    verifier.print_header("ERROR HANDLING VERIFICATION")
    
    verifier.instruction("Try to start a session while one is already active")
    verifier.wait_for_enter()
    
    verifier.ask_check("Does it show an error message preventing multiple sessions?")
    
    verifier.instruction("Try to load a non-existent CSV file (if possible)")
    verifier.wait_for_enter()
    
    verifier.ask_check("Does it handle the error gracefully?")


def main():
    """Run dashboard verification."""
    print("\n" + "=" * 70)
    print("  STRESSSENSE-360 DASHBOARD VERIFICATION")
    print("=" * 70)
    print("\nThis script will guide you through verifying dashboard functionality.")
    print("Have the dashboard ready to launch.")
    
    input("\nPress Enter to start...")
    
    verifier = DashboardVerifier()
    
    # Run verification sections
    verify_demo_mode(verifier)
    verify_csv_upload(verifier)
    verify_live_mode_ui(verifier)
    verify_field_validation_tab(verifier)
    verify_export_functionality(verifier)
    verify_ground_truth_toggle(verifier)
    verify_visual_quality(verifier)
    verify_error_handling(verifier)
    
    # Print summary
    verifier.print_summary()
    
    return 0 if verifier.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
