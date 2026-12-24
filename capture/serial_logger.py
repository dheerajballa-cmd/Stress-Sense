"""
Serial Logger for NeuroSense Glove
===================================
Captures CSV-formatted data from the NeuroSense Glove over USB serial.

Expected glove output format:
    timestamp,GSR,BPM,RR_interval,skin_temp

Output CSV format:
    timestamp_ms,subject_id,GSR,BPM,RR_interval,skin_temp

Usage:
    python capture/serial_logger.py --port COM3 --subject S01
    python capture/serial_logger.py --port /dev/ttyUSB0 --subject S02 --baud 115200
    python capture/serial_logger.py --auto-detect --subject S01
"""

import argparse
import csv
import datetime
import sys
import time
from pathlib import Path
from typing import Optional, Dict, Any

import serial
import serial.tools.list_ports


class SerialLogger:
    """Captures and validates data from NeuroSense Glove over serial."""
    
    # Validation ranges
    GSR_MIN = 0.0
    GSR_MAX = 100.0  # μS (typical skin conductance range)
    BPM_MIN = 30
    BPM_MAX = 220
    RR_MIN = 300  # ms (220 BPM)
    RR_MAX = 2000  # ms (30 BPM)
    TEMP_MIN = 20.0  # °C
    TEMP_MAX = 42.0  # °C
    
    def __init__(self, port: str, subject_id: str, baud_rate: int = 115200, 
                 output_dir: str = "output/sessions"):
        """
        Initialize serial logger.
        
        Args:
            port: Serial port name (e.g., 'COM3' or '/dev/ttyUSB0')
            subject_id: Subject identifier (e.g., 'S01')
            baud_rate: Serial baud rate (default: 115200)
            output_dir: Directory to save session CSVs
        """
        self.port = port
        self.subject_id = subject_id
        self.baud_rate = baud_rate
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Session state
        self.serial_conn: Optional[serial.Serial] = None
        self.csv_file = None
        self.csv_writer = None
        self.session_start = None
        self.record_count = 0
        self.invalid_count = 0
        self.firmware_version = "unknown"
        
    def auto_detect_port(self) -> Optional[str]:
        """Auto-detect NeuroSense Glove serial port."""
        ports = list(serial.tools.list_ports.comports())
        
        if not ports:
            print("❌ No serial ports found")
            return None
        
        print(f"🔍 Found {len(ports)} serial port(s):")
        for i, port in enumerate(ports):
            print(f"  [{i}] {port.device} - {port.description}")
        
        # Try to find ESP32 or Arduino-like device
        for port in ports:
            desc = port.description.lower()
            if any(keyword in desc for keyword in ['esp32', 'cp210', 'ch340', 'ftdi', 'arduino']):
                print(f"✓ Auto-detected likely device: {port.device}")
                return port.device
        
        # If no auto-detection, ask user
        if len(ports) == 1:
            print(f"✓ Using only available port: {ports[0].device}")
            return ports[0].device
        
        try:
            choice = int(input(f"Select port [0-{len(ports)-1}]: "))
            if 0 <= choice < len(ports):
                return ports[choice].device
        except (ValueError, KeyboardInterrupt):
            pass
        
        return None
    
    def connect(self) -> bool:
        """Connect to serial port."""
        try:
            print(f"📡 Connecting to {self.port} at {self.baud_rate} baud...")
            self.serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=1.0,
                write_timeout=1.0
            )
            
            # Wait for connection to stabilize
            time.sleep(2)
            
            # Flush any stale data
            self.serial_conn.reset_input_buffer()
            
            print(f"✓ Connected to {self.port}")
            return True
            
        except serial.SerialException as e:
            print(f"❌ Failed to connect: {e}")
            return False
    
    def validate_record(self, record: Dict[str, Any]) -> bool:
        """
        Validate sensor values are within acceptable ranges.
        
        Args:
            record: Dictionary with keys: GSR, BPM, RR_interval, skin_temp
            
        Returns:
            True if all values are valid, False otherwise
        """
        try:
            gsr = float(record['GSR'])
            bpm = float(record['BPM'])
            rr = float(record['RR_interval'])
            temp = float(record['skin_temp'])
            
            # Validate ranges
            if not (self.GSR_MIN <= gsr <= self.GSR_MAX):
                print(f"⚠️  Invalid GSR: {gsr} (expected {self.GSR_MIN}-{self.GSR_MAX})")
                return False
            
            if not (self.BPM_MIN <= bpm <= self.BPM_MAX):
                print(f"⚠️  Invalid BPM: {bpm} (expected {self.BPM_MIN}-{self.BPM_MAX})")
                return False
            
            if not (self.RR_MIN <= rr <= self.RR_MAX):
                print(f"⚠️  Invalid RR: {rr} ms (expected {self.RR_MIN}-{self.RR_MAX})")
                return False
            
            if not (self.TEMP_MIN <= temp <= self.TEMP_MAX):
                print(f"⚠️  Invalid temp: {temp}°C (expected {self.TEMP_MIN}-{self.TEMP_MAX})")
                return False
            
            return True
            
        except (ValueError, KeyError) as e:
            print(f"⚠️  Validation error: {e}")
            return False
    
    def start_session(self):
        """Start a new logging session."""
        self.session_start = datetime.datetime.now()
        
        # Create output file with timestamp
        timestamp_str = self.session_start.strftime("%Y%m%d_%H%M%S")
        filename = f"{self.subject_id}_{timestamp_str}.csv"
        filepath = self.output_dir / filename
        
        print(f"📝 Starting session: {filename}")
        
        # Open CSV file and write header
        self.csv_file = open(filepath, 'w', newline='', encoding='utf-8')
        
        # Write metadata as comments
        self.csv_file.write(f"# subject_id: {self.subject_id}\n")
        self.csv_file.write(f"# session_start: {self.session_start.isoformat()}\n")
        self.csv_file.write(f"# firmware_version: {self.firmware_version}\n")
        self.csv_file.write(f"# serial_port: {self.port}\n")
        self.csv_file.write(f"# baud_rate: {self.baud_rate}\n")
        
        # Write CSV header
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(['timestamp_ms', 'subject_id', 'GSR', 'BPM', 
                                   'RR_interval', 'skin_temp'])
        self.csv_file.flush()
        
        self.record_count = 0
        self.invalid_count = 0
        
        print(f"✓ Session started, logging to: {filepath}")
        print("   Press Ctrl+C to stop logging")
        print()
    
    def parse_line(self, line: str) -> Optional[Dict[str, Any]]:
        """
        Parse a CSV line from the glove.
        
        Expected format: timestamp,GSR,BPM,RR_interval,skin_temp
        
        Args:
            line: Raw line from serial
            
        Returns:
            Dictionary with parsed values, or None if invalid
        """
        try:
            # Strip whitespace and check if empty
            line = line.strip()
            if not line or line.startswith('#'):
                return None
            
            # Parse CSV
            parts = line.split(',')
            if len(parts) != 5:
                print(f"⚠️  Malformed line (expected 5 fields, got {len(parts)}): {line}")
                return None
            
            record = {
                'timestamp': parts[0].strip(),
                'GSR': parts[1].strip(),
                'BPM': parts[2].strip(),
                'RR_interval': parts[3].strip(),
                'skin_temp': parts[4].strip()
            }
            
            return record
            
        except Exception as e:
            print(f"⚠️  Parse error: {e} | Line: {line}")
            return None
    
    def log_record(self, record: Dict[str, Any]):
        """Write validated record to CSV."""
        # Get timestamp in milliseconds since session start
        now = datetime.datetime.now()
        elapsed_ms = int((now - self.session_start).total_seconds() * 1000)
        
        # Write to CSV
        self.csv_writer.writerow([
            elapsed_ms,
            self.subject_id,
            record['GSR'],
            record['BPM'],
            record['RR_interval'],
            record['skin_temp']
        ])
        self.csv_file.flush()
        
        self.record_count += 1
        
        # Print progress every 10 records
        if self.record_count % 10 == 0:
            print(f"✓ Logged {self.record_count} records ({self.invalid_count} invalid)")
    
    def run(self):
        """Main logging loop."""
        if not self.connect():
            return
        
        self.start_session()
        
        try:
            print("📡 Listening for data...")
            print()
            
            while True:
                try:
                    # Read line from serial
                    if self.serial_conn.in_waiting > 0:
                        line = self.serial_conn.readline().decode('utf-8', errors='ignore')
                        
                        # Parse line
                        record = self.parse_line(line)
                        if record is None:
                            continue
                        
                        # Validate values
                        if self.validate_record(record):
                            self.log_record(record)
                            
                            # Print first few records for verification
                            if self.record_count <= 3:
                                print(f"   Record {self.record_count}: "
                                      f"GSR={record['GSR']}, BPM={record['BPM']}, "
                                      f"RR={record['RR_interval']}, Temp={record['skin_temp']}")
                        else:
                            self.invalid_count += 1
                    
                    # Small delay to prevent CPU spinning
                    time.sleep(0.01)
                    
                except UnicodeDecodeError as e:
                    print(f"⚠️  Decode error: {e}")
                    continue
                    
        except KeyboardInterrupt:
            print("\n\n⏸️  Stopping logger...")
            
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources and close files."""
        # Close CSV file
        if self.csv_file:
            self.csv_file.close()
            print(f"✓ Closed CSV file")
        
        # Close serial connection
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
            print(f"✓ Closed serial connection")
        
        # Print summary
        print(f"\n📊 Session Summary:")
        print(f"   Duration: {(datetime.datetime.now() - self.session_start).total_seconds():.1f} seconds")
        print(f"   Valid records: {self.record_count}")
        print(f"   Invalid records: {self.invalid_count}")
        print(f"   Success rate: {100 * self.record_count / max(1, self.record_count + self.invalid_count):.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Serial logger for NeuroSense Glove",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--port',
        type=str,
        help='Serial port (e.g., COM3 or /dev/ttyUSB0)'
    )
    
    parser.add_argument(
        '--auto-detect',
        action='store_true',
        help='Auto-detect serial port'
    )
    
    parser.add_argument(
        '--subject',
        type=str,
        required=True,
        help='Subject ID (e.g., S01, S02)'
    )
    
    parser.add_argument(
        '--baud',
        type=int,
        default=115200,
        help='Baud rate (default: 115200)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output/sessions',
        help='Output directory for session CSVs (default: output/sessions)'
    )
    
    args = parser.parse_args()
    
    # Determine port
    port = args.port
    if args.auto_detect or not port:
        logger_temp = SerialLogger(port='', subject_id=args.subject, baud_rate=args.baud)
        port = logger_temp.auto_detect_port()
        if not port:
            print("❌ Could not determine serial port")
            sys.exit(1)
    
    # Create logger and run
    logger = SerialLogger(
        port=port,
        subject_id=args.subject,
        baud_rate=args.baud,
        output_dir=args.output_dir
    )
    
    logger.run()


if __name__ == '__main__':
    main()
