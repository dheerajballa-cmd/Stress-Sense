# Capture Module

Data capture utilities for the NeuroSense Glove.

## Components

### 1. `serial_logger.py`
Captures live data from the NeuroSense Glove over USB serial.

**Usage:**
```bash
# Auto-detect port
python capture/serial_logger.py --auto-detect --subject S01

# Specify port
python capture/serial_logger.py --port COM3 --subject S01
python capture/serial_logger.py --port /dev/ttyUSB0 --subject S02
```

**Features:**
- Auto-detects ESP32/Arduino devices
- Validates sensor value ranges in real-time
- Saves session metadata (subject ID, start time, firmware version)
- Graceful disconnect handling
- Progress reporting every 10 records

**Output Format:**
```csv
# subject_id: S01
# session_start: 2024-10-02T12:00:00
# firmware_version: v1.0
# serial_port: COM3
# baud_rate: 115200
timestamp_ms,subject_id,GSR,BPM,RR_interval,skin_temp
0,S01,5.2,72,833,32.5
15234,S01,5.5,74,810,32.6
...
```

### 2. `replay_csv.py`
Replays saved session CSVs at original timing for testing.

**Usage:**
```bash
# Real-time replay
python capture/replay_csv.py --input output/sessions/demo_S01_20241002_120000.csv

# Fast replay (2x speed)
python capture/replay_csv.py --input output/sessions/demo_S01_20241002_120000.csv --speed 2.0

# Save to file
python capture/replay_csv.py --input output/sessions/demo_S01_20241002_120000.csv --output test.csv
```

**Use Cases:**
- Testing pipeline without hardware
- Debugging inference issues  
- Demonstrating the system
- Reproducing field sessions

### 3. `glove_firmware_template.ino`
Arduino/PlatformIO template for ESP32-C3 glove firmware.

**Expected Output Format:**
```
timestamp,GSR,BPM,RR_interval,skin_temp
1234,5.2,72,833,32.5
16789,5.5,74,810,32.6
```

**Integration Notes:**
- Sample interval: ~15 seconds
- Baud rate: 115200
- Requires: HRM2511E integration, DS18B20 library, GSR calibration

## Validation Ranges

| Sensor | Min | Max | Unit |
|--------|-----|-----|------|
| GSR | 0.0 | 100.0 | μS |
| BPM | 30 | 220 | - |
| RR Interval | 300 | 2000 | ms |
| Skin Temp | 20.0 | 42.0 | °C |

Records outside these ranges are flagged as invalid.

## Testing

Run the Epic 1 test suite:
```bash
python scripts/test_epic1.py
```

This validates:
- CSV format and metadata
- Replay functionality
- Validation logic
- Module imports

## Demo Data

A demo session is included at:
```
output/sessions/demo_S01_20241002_120000.csv
```

This contains 20 records spanning ~5 minutes with realistic stress response patterns:
- Baseline (5 records): Low GSR (~5-6 μS), moderate BPM (~72-80)
- Stress phase (8 records): High GSR (~7-10 μS), elevated BPM (~82-98)
- Recovery (7 records): Decreasing GSR (~9-7 μS), declining BPM (~96-79)

## Requirements

Install dependencies:
```bash
pip install -r capture/requirements.txt
```

## Field Deployment Checklist

Before collecting real data:

- [ ] Glove firmware outputs CSV-formatted lines at ~15s intervals
- [ ] Serial port identified (use `--auto-detect`)
- [ ] Subject ID assigned
- [ ] Output directory exists (`output/sessions/`)
- [ ] Test with 1-minute capture before full session
- [ ] Verify no NaNs in test capture
- [ ] Confirm GSR/BPM/temp values in expected ranges

## Troubleshooting

**"No serial ports found"**
- Check USB cable connection
- Verify glove is powered on
- Try different USB port
- On Linux: check user is in `dialout` group

**"Permission denied" (Linux)**
```bash
sudo usermod -a -G dialout $USER
# Log out and back in
```

**Invalid sensor values**
- Check sensor connections
- Verify firmware calibration
- Inspect raw serial output: `screen /dev/ttyUSB0 115200` (Linux) or PuTTY (Windows)

**Glove disconnects mid-session**
- Use USB cable with data lines (not charge-only)
- Check power supply stability
- Reduce sampling rate if data rate is too high
