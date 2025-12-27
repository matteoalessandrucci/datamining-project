
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# 1. Load Data
try:
    df = pd.read_csv('df_target_clustered.csv')
    print("Dataset loaded.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# 2. Mapping
region_mapping = {
    'Lombardia': 'North', 'Piemonte': 'North', 'Veneto': 'North', 'Liguria': 'North',
    'Toscana': 'Center', 'Emilia-Romagna': 'Center', 'Marche': 'Center', 'Lazio': 'Center',
    'Campania': 'South', 'Puglia': 'South', 'Sicilia': 'South', 'Calabria': 'South', 'Sardegna': 'South'
}

df_task3 = df.dropna(subset=['region']).copy()
df_task3['macro_zone'] = df_task3['region'].map(region_mapping)

print("Target Distribution:")
print(df_task3['macro_zone'].value_counts(dropna=False))

# Drop rows with unmapped macro_zone (if any)
df_task3 = df_task3.dropna(subset=['macro_zone'])

# 3. Feature Selection
# Audio Features (Librosa)
audio_feats = ['bpm', 'centroid', 'rolloff', 'flux', 'rms', 'flatness', 'spectral_complexity', 'pitch']
# Lyrical Features
lyric_feats = ['swear_density', 'lyrical_entropy', 'lexical_density', 'words_per_minute', 'n_tokens']
# Metadata/Other (Encoding needed for some?)
# KMeans Labels as features?
cluster_feats = ['KMeans_Audio', 'KMeans_Lyrics']

features = audio_feats + lyric_feats + cluster_feats
target = 'macro_zone'

X = df_task3[features].copy()
y = df_task3[target]

# Handle NaN and Inf
X = X.replace([np.inf, -np.inf], np.nan)
print(f"NaN in features before fill: {X.isna().sum().sum()}")
X = X.fillna(0) # Simple imputation for now

# Encode Macro Zone
le = LabelEncoder()
y_enc = le.fit_transform(y)
print(f"Classes: {le.classes_}")

# 4. Model Training
X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Feature Importance
print("\n--- Feature Importance ---")
imps = rf.feature_importances_
feat_imp = pd.DataFrame({'Feature': features, 'Importance': imps}).sort_values(by='Importance', ascending=False)
print(feat_imp.head(10))
