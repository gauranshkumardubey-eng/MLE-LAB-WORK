import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
df = pd.read_csv("F:\ML\Hospital_Readmisison_Dataset\Preprocessed_data.csv")

Logis_Reg = LogisticRegression(penalty="l2", C=.9)
x = df.iloc[:,1:-1]
y = df.iloc[:,-1]

X_Train,X_Test,Y_Train,Y_Test = train_test_split(x,y, train_size =.95)
ST = StandardScaler()
X_tr = ST.fit_transform(X_Train)
X_te = ST.transform(X_Test)

Logis_Reg.fit(X_tr,Y_Train)

Y_Prob = Logis_Reg.predict_proba(X_te)[:,1]
roc = roc_auc_score(Y_Test,Y_Prob)
print(roc)
