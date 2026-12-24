"""
Session Manager for Live Mode
==============================

Handles session controls, phase markers, and real-time data streaming.

Author: StressSense-360 Team
Date: 2024-11-26
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import time

import pandas as pd


class SessionManager:
    """Manages live session state and phase markers."""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.session_active = False
        self.session_id: Optional[str] = None
        self.session_start: Optional[datetime] = None
        self.subject_id: str = "S01"
        
        self.phase_markers: List[Dict] = []
        self.current_phase: str = "baseline"
        
        # Paths
        self.inference_log_path: Optional[Path] = None
        self.session_csv_path: Optional[Path] = None
        self.phase_markers_path: Optional[Path] = None
    
    def start_session(self, subject_id: str) -> Tuple[bool, str]:
        """Start a new session."""
        if self.session_active:
            return False, "Session already active. Stop current session first."
        
        self.subject_id = subject_id
        self.session_id = f"{subject_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_start = datetime.now()
        self.session_active = True
        self.phase_markers = []
        
        # Create session directory
        session_dir = self.output_dir / "sessions" / self.session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize files
        self.inference_log_path = session_dir / "inference_log.jsonl"
        self.session_csv_path = session_dir / "raw_data.csv"
        self.phase_markers_path = session_dir / "phase_markers.json"
        
        # Create CSV header
        with open(self.session_csv_path, 'w') as f:
            f.write("# subject_id: {}\n".format(subject_id))
            f.write("# session_start: {}\n".format(self.session_start.isoformat()))
            f.write("# session_id: {}\n".format(self.session_id))
            f.write("timestamp_ms,subject_id,GSR,BPM,RR_interval,skin_temp\n")
        
        # Create inference log
        with open(self.inference_log_path, 'w') as f:
            pass  # Empty file
        
        # Save initial phase marker
        self.add_phase_marker("baseline")
        
        return True, f"Session {self.session_id} started"
    
    def stop_session(self) -> Tuple[bool, str]:
        """Stop the current session."""
        if not self.session_active:
            return False, "No active session"
        
        # Save final phase markers
        self._save_phase_markers()
        
        session_id = self.session_id
        self.session_active = False
        self.session_id = None
        self.session_start = None
        
        return True, f"Session {session_id} stopped and saved"
    
    def add_phase_marker(self, phase: str, notes: str = "") -> bool:
        """Add a phase marker at the current time."""
        if not self.session_active:
            return False
        
        marker = {
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": (datetime.now() - self.session_start).total_seconds(),
            "phase": phase,
            "notes": notes
        }
        
        self.phase_markers.append(marker)
        self.current_phase = phase
        self._save_phase_markers()
        
        return True
    
    def _save_phase_markers(self):
        """Save phase markers to JSON file."""
        if self.phase_markers_path:
            with open(self.phase_markers_path, 'w') as f:
                json.dump({
                    "session_id": self.session_id,
                    "subject_id": self.subject_id,
                    "session_start": self.session_start.isoformat() if self.session_start else None,
                    "markers": self.phase_markers
                }, f, indent=2)
    
    def get_session_info(self) -> Dict:
        """Get current session information."""
        if not self.session_active:
            return {"active": False}
        
        return {
            "active": True,
            "session_id": self.session_id,
            "subject_id": self.subject_id,
            "session_start": self.session_start.isoformat() if self.session_start else None,
            "elapsed_seconds": (datetime.now() - self.session_start).total_seconds() if self.session_start else 0,
            "current_phase": self.current_phase,
            "phase_count": len(self.phase_markers)
        }
    
    def load_phase_markers(self, session_path: str) -> List[Dict]:
        """Load phase markers from a completed session."""
        markers_file = Path(session_path).parent / "phase_markers.json"
        
        if not markers_file.exists():
            return []
        
        try:
            with open(markers_file, 'r') as f:
                data = json.load(f)
                return data.get("markers", [])
        except:
            return []


class InferenceLogReader:
    """Reads and monitors inference log file for live updates."""
    
    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.last_position = 0
        self.last_modified = 0
    
    def has_updates(self) -> bool:
        """Check if log file has new data."""
        if not self.log_path.exists():
            return False
        
        current_modified = self.log_path.stat().st_mtime
        return current_modified > self.last_modified
    
    def read_new_entries(self) -> List[Dict]:
        """Read new entries from the log file."""
        if not self.log_path.exists():
            return []
        
        new_entries = []
        
        try:
            with open(self.log_path, 'r') as f:
                # Seek to last position
                f.seek(self.last_position)
                
                # Read new lines
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            entry = json.loads(line)
                            new_entries.append(entry)
                        except json.JSONDecodeError:
                            continue
                
                # Update position
                self.last_position = f.tell()
            
            # Update modified time
            self.last_modified = self.log_path.stat().st_mtime
        
        except Exception as e:
            print(f"Error reading log: {e}")
        
        return new_entries
    
    def read_all(self) -> List[Dict]:
        """Read all entries from the log file."""
        if not self.log_path.exists():
            return []
        
        entries = []
        
        try:
            with open(self.log_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            entry = json.loads(line)
                            entries.append(entry)
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            print(f"Error reading log: {e}")
        
        return entries


class CSVMonitor:
    """Monitors CSV file for new records in live mode."""
    
    def __init__(self, csv_path: str):
        self.csv_path = Path(csv_path)
        self.last_line_count = 0
    
    def has_updates(self) -> bool:
        """Check if CSV has new records."""
        if not self.csv_path.exists():
            return False
        
        try:
            with open(self.csv_path, 'r') as f:
                current_lines = sum(1 for _ in f)
            
            return current_lines > self.last_line_count
        except:
            return False
    
    def read_new_records(self) -> pd.DataFrame:
        """Read new records from CSV."""
        if not self.csv_path.exists():
            return pd.DataFrame()
        
        try:
            df = pd.read_csv(self.csv_path, comment='#')
            
            if len(df) > self.last_line_count:
                new_records = df.iloc[self.last_line_count:]
                self.last_line_count = len(df)
                return new_records
            
            return pd.DataFrame()
        
        except Exception as e:
            print(f"Error reading CSV: {e}")
            return pd.DataFrame()
    
    def read_all(self) -> pd.DataFrame:
        """Read all records from CSV."""
        if not self.csv_path.exists():
            return pd.DataFrame()
        
        try:
            df = pd.read_csv(self.csv_path, comment='#')
            self.last_line_count = len(df)
            return df
        except:
            return pd.DataFrame()


if __name__ == "__main__":
    """Test session manager."""
    
    # Test session lifecycle
    manager = SessionManager()
    
    # Start session
    success, msg = manager.start_session("TEST_S01")
    print(f"Start: {msg}")
    assert success
    
    # Add phase markers
    time.sleep(1)
    manager.add_phase_marker("cognitive_stress", "Serial subtraction task")
    
    time.sleep(1)
    manager.add_phase_marker("recovery", "Rest period")
    
    # Get info
    info = manager.get_session_info()
    print(f"Session info: {info}")
    
    # Stop session
    success, msg = manager.stop_session()
    print(f"Stop: {msg}")
    assert success
    
    print("\n✅ Session manager test passed")
