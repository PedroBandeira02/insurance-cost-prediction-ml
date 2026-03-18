from statsmodels.formula.api import ols
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

def train_models_lr (x_train, y_train):
    df_train = x_train.copy()
    df_train['charges'] = y_train

    formula_lr4 = "charges ~ " + " + ".join(x_train.columns)

    lr1 = ols('charges ~ age + bmi + smoker_bin + bmi_smoker + age_smoker', data= df_train).fit()
    lr2 = ols('charges ~ age + bmi + smoker_bin + bmi_smoker + age_smoker + children', data= df_train).fit()
    lr3 = ols('charges ~ age + smoker_bin + bmi_smoker + age_smoker', data= df_train).fit()
    lr4 = ols(formula_lr4, data=df_train).fit()
    
    return lr1, lr2, lr3, lr4

def train_models_tree (x_train, y_train):
    dtr = DecisionTreeRegressor(max_depth= 6, random_state= 0)
    dtr.fit(x_train, y_train)

    rfr = RandomForestRegressor(max_depth= 6, random_state= 0)
    rfr.fit(x_train, y_train)

    return dtr, rfr
