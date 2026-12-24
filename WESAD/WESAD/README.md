# WESAD Dataset

This directory should contain the WESAD (Wearable Stress and Affect Detection) dataset.

## ⚠️ Dataset Not Included in Repository

The WESAD dataset (~15GB) is **NOT included** in this Git repository due to its large size and licensing restrictions.

## 📥 How to Download

1. **Official Source:** Download from the official WESAD repository:
   - URL: https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx
   - Paper: Schmidt et al., "Introducing WESAD, a multimodal dataset for Wearable Stress and Affect Detection" (ICMI 2018)

2. **Extract the dataset:**
   ```bash
   # Extract the downloaded file to this directory
   # You should have folders: S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S13, S14, S15, S16, S17
   ```

3. **Verify structure:**
   ```
   WESAD/
   └── WESAD/
       ├── S2/
       │   ├── S2.pkl
       │   ├── S2_respiban.txt
       │   ├── S2_E4_Data.zip
       │   ├── S2_quest.csv
       │   └── S2_readme.txt
       ├── S3/
       ├── ...
       └── S17/
   ```

## 📊 Dataset Contents

The WESAD dataset contains physiological and motion data from 15 subjects during stress-inducing tasks:

- **Signals:** ECG, EDA (GSR), EMG, respiration, body temperature, accelerometer
- **Conditions:** Baseline, Stress (TSST), Amusement, Meditation
- **Devices:** RespiBAN chest-worn sensor, Empatica E4 wrist-worn sensor

## 🔬 Usage in StressSense-360

After downloading, you can run the WESAD evaluation notebook:

```bash
python notebooks/06_wesad_evaluation.py
```

This will:
- Load the WESAD data
- Extract features using StressSense feature extractor
- Evaluate the trained model on real-world data
- Generate cross-subject validation results

## 📄 Citation

If you use the WESAD dataset, please cite:

```bibtex
@inproceedings{schmidt2018introducing,
  title={Introducing WESAD, a multimodal dataset for Wearable Stress and Affect Detection},
  author={Schmidt, Philip and Reiss, Attila and Duerichen, Robert and Marberger, Claus and Van Laerhoven, Kristof},
  booktitle={Proceedings of the 20th ACM International Conference on Multimodal Interaction},
  pages={400--408},
  year={2018}
}
```

## 🔒 License

The WESAD dataset is provided under its own license. Please review the license terms when downloading.

## ❓ Troubleshooting

**Q: Why isn't the dataset included?**  
A: The dataset is ~15GB and exceeds GitHub's file size limits. It must be downloaded separately.

**Q: Do I need WESAD to use StressSense-360?**  
A: No! You can use the synthetic data (`NeuroSense_Synthetic_1000_clean.xlsx`) or your own data. WESAD is only needed for cross-dataset validation.

**Q: Where are the processed WESAD features?**  
A: Processed features are in `stresssense_wesad/wesad_stresssense_features.csv` (included in repo).
