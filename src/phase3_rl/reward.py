def risk_adjusted_reward(ret, turnover, concentration, lambda_vol=0.5, lambda_turn=0.01, lambda_conc=0.1):
    return ret - lambda_vol * (ret ** 2) - lambda_turn * turnover - lambda_conc * concentration
