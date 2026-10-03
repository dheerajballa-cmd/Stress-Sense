import sys
sys.path.insert(0, r'c:\Users\balla\OneDrive - SRM University, AP - Amaravathi\Desktop\Stress')

from src.sensing.preprocessing import preprocess
from src.sensing.feature_extraction import build_feature_matrix
from src.sensing.fusion_layer import build_state_vectors, build_sequences

print('--- PREPROCESSING ---')
df = preprocess()
print('Shape:', df.shape, '  Subjects:', df['subject_id'].nunique())
print('Label dist:', df['label'].value_counts().sort_index().to_dict())

print()
print('--- FEATURE EXTRACTION ---')
feat_df = build_feature_matrix(df)
print('Feature matrix:', feat_df.shape)
feat_cols = [c for c in feat_df.columns if c not in ('label','subject_id','seq_pos_start')]
print('Total features:', len(feat_cols))
print('GSR   features:', [c for c in feat_cols if c.startswith('gsr_')])
print('HRV   features:', [c for c in feat_cols if c.startswith('hrv_')])
print('Temp  features:', [c for c in feat_cols if c.startswith('temp_')])

print()
print('--- FUSION LAYER ---')
X, y, feat_names, scaler, feat_aug = build_state_vectors(feat_df)
print('State vectors:', X.shape)
print('Stress types:', feat_aug['stress_type'].value_counts().to_dict())
print('Discordance  mean:', round(feat_aug['discordance_score'].mean(), 3))

print()
print('--- SEQUENCES FOR LSTM-TCN ---')
X_seq, y_seq, forecast_labels, subj_ids, _, _ = build_sequences(feat_df, seq_len=10)
print('Sequence tensor:', X_seq.shape, ' (N x seq_len x features)')
print('Label tensor   :', y_seq.shape)

print()
print('ALL MODULES VERIFIED OK')
