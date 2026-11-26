from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/"data"/"student_performance.csv").drop_duplicates()
X,y=df.drop(columns="final_grade"),df.final_grade
num=X.select_dtypes(include=np.number).columns.tolist()
cat=X.select_dtypes(exclude=np.number).columns.tolist()
prep=ColumnTransformer([("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),cat)])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
models={"Linear Regression":LinearRegression(),"Random Forest":RandomForestRegressor(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1),"Gradient Boosting":GradientBoostingRegressor(n_estimators=180,learning_rate=.05,max_depth=2,loss="huber",random_state=42),"Extra Trees":ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1)}
rows=[]; fitted={}
for name,est in models.items():
 p=Pipeline([("preprocessing",prep),("model",est)]); p.fit(Xtr,ytr); pred=p.predict(Xte); fitted[name]=p
 rows.append({"Model":name,"MAE":mean_absolute_error(yte,pred),"RMSE":np.sqrt(mean_squared_error(yte,pred)),"R2":r2_score(yte,pred)})
results=pd.DataFrame(rows).sort_values("RMSE"); results.to_csv(ROOT/"outputs"/"model_comparison.csv",index=False)
best_name=results.iloc[0].Model; best=fitted[best_name]; joblib.dump(best,ROOT/"models"/"best_student_performance_model.joblib")
pd.DataFrame({"Actual_Final_Grade":yte,"Predicted_Final_Grade":best.predict(Xte)}).to_csv(ROOT/"outputs"/"test_predictions.csv",index=False)
print(results.to_string(index=False)); print("Best model:",best_name)
