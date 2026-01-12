def predict_gpr_transform(gpr_model, 
                          X_pred_raw, 
                          x_stand_obj, 
                          transform = lambda y:y):
    """
    Outputs of gpr_model.predict() are flat regardless of the input shape
    """
    X_pred = x_stand_obj.transform(X_pred_raw)
    Y_pred_raw, Sig_pred_raw = gpr_model.predict(X_pred, return_std=True)
    Y_pred_raw = transform(Y_pred_raw)
    return(Y_pred_raw, Sig_pred_raw)
