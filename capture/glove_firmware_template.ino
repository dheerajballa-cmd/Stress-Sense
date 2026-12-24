/*
 * NeuroSense Glove Firmware Template
 * ===================================
 * Minimal firmware for ESP32-C3 that outputs CSV-formatted sensor data.
 * 
 * Hardware:
 *   - ESP32-C3
 *   - GSR sensor (analog input)
 *   - HRM2511E heart rate sensor (I2C or serial)
 *   - DS18B20 temperature sensor (OneWire)
 * 
 * Output format (over USB serial at 115200 baud):
 *   timestamp,GSR,BPM,RR_interval,skin_temp
 * 
 * Example output:
 *   1234,5.2,72,833,32.5
 *   16789,5.5,74,810,32.6
 * 
 * Sampling rate: ~15 seconds per record (or as fast as HRM provides stable RR)
 */

// Pin definitions (adjust for your hardware)
#define GSR_PIN A0           // Analog pin for GSR sensor
#define TEMP_PIN 4           // Digital pin for DS18B20 (OneWire)
// HRM2511E typically uses I2C or hardware serial

// Libraries (install via Arduino Library Manager or PlatformIO)
// #include <Wire.h>              // For I2C (HRM sensor)
// #include <OneWire.h>           // For DS18B20
// #include <DallasTemperature.h> // For DS18B20

// Sampling interval
const unsigned long SAMPLE_INTERVAL_MS = 15000; // 15 seconds

// Global state
unsigned long lastSampleTime = 0;
unsigned long sessionStartTime = 0;

void setup() {
  // Initialize serial
  Serial.begin(115200);
  while (!Serial) {
    delay(10);
  }
  
  // Print firmware info (optional, as comment lines starting with #)
  Serial.println("# NeuroSense Glove Firmware v1.0");
  Serial.println("# ESP32-C3 + GSR + HRM2511E + DS18B20");
  
  // Initialize sensors
  pinMode(GSR_PIN, INPUT);
  
  // TODO: Initialize HRM2511E (I2C or serial)
  // Wire.begin();
  // hrm.begin();
  
  // TODO: Initialize DS18B20
  // OneWire oneWire(TEMP_PIN);
  // DallasTemperature tempSensor(&oneWire);
  // tempSensor.begin();
  
  sessionStartTime = millis();
  
  delay(1000); // Allow sensors to stabilize
  
  Serial.println("# Ready");
}

void loop() {
  unsigned long currentTime = millis();
  
  // Check if it's time for next sample
  if (currentTime - lastSampleTime >= SAMPLE_INTERVAL_MS) {
    lastSampleTime = currentTime;
    
    // Timestamp (milliseconds since session start)
    unsigned long timestamp = currentTime - sessionStartTime;
    
    // Read GSR (analog voltage, convert to microsiemens)
    int gsrRaw = analogRead(GSR_PIN);
    float gsr = mapGSR(gsrRaw);
    
    // Read heart rate and RR interval from HRM2511E
    // TODO: Replace with actual HRM2511E read
    float bpm = 72.0;           // Placeholder
    float rr_interval = 833.0;  // Placeholder (ms)
    
    // Read skin temperature from DS18B20
    // TODO: Replace with actual DS18B20 read
    float skinTemp = 32.5;      // Placeholder (°C)
    
    // Output CSV line
    Serial.print(timestamp);
    Serial.print(",");
    Serial.print(gsr, 1);        // 1 decimal place
    Serial.print(",");
    Serial.print(bpm, 0);        // No decimals
    Serial.print(",");
    Serial.print(rr_interval, 0); // No decimals
    Serial.print(",");
    Serial.println(skinTemp, 1); // 1 decimal place
  }
  
  // Small delay to prevent busy-waiting
  delay(100);
}

// Helper: Map GSR raw ADC value to microsiemens
float mapGSR(int raw) {
  // Example calibration (adjust for your sensor)
  // Typical range: 0-100 μS
  float voltage = (raw / 4095.0) * 3.3; // ESP32-C3 ADC: 12-bit, 3.3V
  float gsr = voltage * 10.0;           // Simple linear mapping
  return constrain(gsr, 0.0, 100.0);
}

/*
 * Integration Notes:
 * ------------------
 * 
 * HRM2511E Integration:
 *   - If using I2C: Wire.requestFrom(...), read BPM and RR registers
 *   - If using serial: Parse incoming UART packets for HR data
 *   - Wait for stable reading (confidence > 80%) before sampling
 * 
 * DS18B20 Integration:
 *   - OneWire oneWire(TEMP_PIN);
 *   - DallasTemperature sensors(&oneWire);
 *   - sensors.requestTemperatures();
 *   - float temp = sensors.getTempCByIndex(0);
 * 
 * GSR Sensor:
 *   - Most GSR sensors output 0-3.3V proportional to skin conductance
 *   - Calibrate: measure voltage at known resistance, build lookup table
 *   - Apply smoothing filter (moving average) to reduce noise
 * 
 * Power Management:
 *   - ESP32 can deep sleep between samples to save battery
 *   - Wake every 15s, sample, transmit, sleep
 *   - For USB logging, stay awake (deep sleep disables USB serial)
 * 
 * Error Handling:
 *   - If sensor read fails, output "NaN" or skip that field
 *   - Add checksum or sequence number if data integrity is critical
 */
