from .evaluate_cuhk import evaluate

def evaluate_rstp(data,cfg,protocol):
    if protocol not in ("transfer","rstp_test"):
        raise ValueError("Specify the training domain")
    return evaluate(*data,cfg)
