"""
CSV Replay Utility
==================
Replays a saved session CSV at the original timestamps, simulating a live glove.

This is useful for:
- Testing the pipeline without hardware
- Debugging inference issues
- Demonstrating the system

Usage:
    python capture/replay_csv.py --input output/sessions/S01_20241002_120000.csv
    python capture/replay_csv.py --input output/sessions/S01_20241002_120000.csv --speed 2.0
    python capture/replay_csv.py --input output/sessions/S01_20241002_120000.csv --output stdout
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Optional, TextIO


class CSVReplayer:
    """Replays saved session CSV at original timing."""
    
    def __init__(self, input_file: str, output_stream: Optional[TextIO] = None, 
                 speed: float = 1.0):
        """
        Initialize CSV replayer.
        
        Args:
            input_file: Path to saved session CSV
            output_stream: Output stream (default: stdout)
            speed: Playback speed multiplier (1.0 = real-time, 2.0 = 2x speed)
        """
        self.input_file = Path(input_file)
        self.output_stream = output_stream or sys.stdout
        self.speed = speed
        
        if not self.input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
    
    def parse_metadata(self, file_handle) -> dict:
        """Parse metadata from CSV header comments."""
        metadata = {}
        
        # Read metadata lines (starting with #)
        pos = file_handle.tell()
        for line in file_handle:
            if line.startswith('#'):
                # Parse "# key: value" format
                if ':' in line:
                    key, value = line[1:].split(':', 1)
                    metadata[key.strip()] = value.strip()
            else:
                # Reset to start of data
                file_handle.seek(pos)
                break
            pos = file_handle.tell()
        
        return metadata
    
    def replay(self):
        """Replay CSV file at original timing."""
        print(f"🎬 Replaying: {self.input_file}", file=sys.stderr)
        print(f"   Speed: {self.speed}x", file=sys.stderr)
        print(f"   Output: {'stdout' if self.output_stream == sys.stdout else 'file'}", file=sys.stderr)
        print(file=sys.stderr)
        
        with open(self.input_file, 'r', encoding='utf-8') as f:
            # Parse metadata
            metadata = self.parse_metadata(f)
            
            if metadata:
                print("📋 Session Metadata:", file=sys.stderr)
                for key, value in metadata.items():
                    print(f"   {key}: {value}", file=sys.stderr)
                print(file=sys.stderr)
            
            # Read CSV
            reader = csv.DictReader(f)
            
            # Verify expected columns
            expected_cols = ['timestamp_ms', 'subject_id', 'GSR', 'BPM', 
                           'RR_interval', 'skin_temp']
            if not all(col in reader.fieldnames for col in expected_cols):
                print(f"❌ Missing columns. Expected: {expected_cols}", file=sys.stderr)
                print(f"   Got: {reader.fieldnames}", file=sys.stderr)
                return
            
            # Emit CSV header to output
            print(','.join(expected_cols[1:]), file=self.output_stream)  # Skip timestamp_ms
            self.output_stream.flush()
            
            print("📡 Starting replay...", file=sys.stderr)
            print("   Press Ctrl+C to stop", file=sys.stderr)
            print(file=sys.stderr)
            
            # Replay records
            records = list(reader)
            if not records:
                print("❌ No records found in CSV", file=sys.stderr)
                return
            
            print(f"✓ Loaded {len(records)} records", file=sys.stderr)
            
            try:
                prev_timestamp = 0
                start_time = time.time()
                
                for i, record in enumerate(records):
                    # Get timestamp
                    timestamp_ms = int(record['timestamp_ms'])
                    
                    # Calculate delay (scaled by speed)
                    if i > 0:
                        delay_ms = timestamp_ms - prev_timestamp
                        delay_sec = (delay_ms / 1000.0) / self.speed
                        
                        if delay_sec > 0:
                            time.sleep(delay_sec)
                    
                    # Emit record (without timestamp_ms)
                    output_line = f"{record['subject_id']},{record['GSR']}," \
                                  f"{record['BPM']},{record['RR_interval']}," \
                                  f"{record['skin_temp']}"
                    
                    print(output_line, file=self.output_stream)
                    self.output_stream.flush()
                    
                    # Progress update every 10 records
                    if (i + 1) % 10 == 0:
                        elapsed = time.time() - start_time
                        print(f"   Progress: {i+1}/{len(records)} records "
                              f"({elapsed:.1f}s elapsed)", file=sys.stderr)
                    
                    prev_timestamp = timestamp_ms
                
                # Summary
                total_elapsed = time.time() - start_time
                print(f"\n✓ Replay complete!", file=sys.stderr)
                print(f"   Records: {len(records)}", file=sys.stderr)
                print(f"   Duration: {total_elapsed:.1f}s", file=sys.stderr)
                print(f"   Rate: {len(records) / max(0.1, total_elapsed):.1f} records/sec", 
                      file=sys.stderr)
                
            except KeyboardInterrupt:
                print(f"\n\n⏸️  Replay stopped by user", file=sys.stderr)
                print(f"   Emitted {i+1}/{len(records)} records", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="Replay saved session CSV at original timing",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input CSV file (saved session)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='stdout',
        help='Output destination: stdout (default) or file path'
    )
    
    parser.add_argument(
        '--speed',
        type=float,
        default=1.0,
        help='Playback speed multiplier (default: 1.0 = real-time)'
    )
    
    args = parser.parse_args()
    
    # Determine output stream
    output_stream = sys.stdout
    if args.output != 'stdout':
        output_stream = open(args.output, 'w', encoding='utf-8')
    
    try:
        replayer = CSVReplayer(
            input_file=args.input,
            output_stream=output_stream,
            speed=args.speed
        )
        replayer.replay()
    finally:
        if output_stream != sys.stdout:
            output_stream.close()


if __name__ == '__main__':
    main()
