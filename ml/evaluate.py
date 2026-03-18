from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

def avaliacao_modelos_lr (lr1, lr2, lr3, lr4):
    sumarios = {}

    sum1 = lr1.summary()
    sum2 = lr2.summary()
    sum3 = lr3.summary()
    sum4 = lr4.summary()

    sumarios['Sumario_1'] = sum1
    sumarios['Sumario_2'] = sum2
    sumarios['Sumario_3'] = sum3
    sumarios['Sumario_4'] = sum4

    return sumarios

def avaliacao_modelos_tree (dtr, rfr, x_val, y_val):
    metricas_dtr = {}
    metricas_rfr = {}

    y_pred_dtr = dtr.predict(x_val)
    y_pred_rfr = rfr.predict(x_val)

    r2_dtr = r2_score(y_val, y_pred_dtr)
    r2_rfr = r2_score(y_val, y_pred_rfr)
    mae_dtr = mean_absolute_error(y_val, y_pred_dtr)
    mae_rfr = mean_absolute_error(y_val, y_pred_rfr)
    rmse_dtr = np.sqrt(mean_squared_error(y_val, y_pred_dtr))
    rmse_rfr = np.sqrt(mean_squared_error(y_val, y_pred_rfr))

    metricas_dtr["R2"] = r2_dtr
    metricas_dtr["MAE"] = mae_dtr
    metricas_dtr["RMSE"] = rmse_dtr

    metricas_rfr["R2"] = r2_rfr
    metricas_rfr["MAE"] = mae_rfr
    metricas_rfr["RMSE"] = rmse_rfr

    return metricas_dtr, metricas_rfr
