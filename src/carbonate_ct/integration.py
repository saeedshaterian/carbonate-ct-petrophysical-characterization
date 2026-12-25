"""Numerical routines extracted from historical research workflows."""





def rank_agreement(x_sign, y_sign):
    if x_sign == 0 or y_sign == 0:
        return "TIE"

    if x_sign == y_sign:
        return "CONCORDANT"

    return "DISCORDANT"
