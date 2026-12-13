import json
import pickle
from pathlib import Path
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
data_dir = ROOT.parent / 'data'
source = data_dir / 'titanic.csv'
if not source.exists():
    source = data_dir / 'titanic_train.csv'
df = pd.read_csv(source)
df.columns = df.columns.str.strip().str.lower()
df = df.dropna(subset=['fare'])
features = ['pclass', 'sex', 'age', 'sibsp', 'parch']
X = pd.get_dummies(df[features], columns=['sex'], dtype=int)
y = df['fare']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
model = make_pipeline(SimpleImputer(strategy='median'), LinearRegression())
model.fit(X_train, y_train)
pred = model.predict(X_test)
metrics = {'train_rows':len(X_train), 'test_rows':len(X_test), 'MAE':mean_absolute_error(y_test,pred), 'RMSE':float(mean_squared_error(y_test,pred)**.5), 'R2':r2_score(y_test,pred)}
# Refit on all available data after the independent holdout evaluation.
model.fit(X,y)
with (ROOT/'model.pkl').open('wb') as f:
    pickle.dump({'model':model,'columns':list(X.columns)}, f)
(ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
print(json.dumps(metrics,indent=2))
