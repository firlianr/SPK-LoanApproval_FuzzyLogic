# fuzzy_model.py
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ---------------------------
# Load dataset & imputasi (sama seperti di Colab)
# ---------------------------
URL = 'https://raw.githubusercontent.com/firlianr/SPK/main/loan_prediction.csv'
_df = pd.read_csv(URL)

# Imputasi numerik
for c in ['LoanAmount', 'Loan_Amount_Term']:
    _df[c].fillna(_df[c].median(), inplace=True)

# Imputasi kategorikal
for c in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
    _df[c].fillna(_df[c].mode()[0], inplace=True)

# Imputasi Credit_History
_df['Credit_History'].fillna(_df['Credit_History'].mode()[0], inplace=True)

# Subset yang dipakai untuk fuzzy
_df_fuzzy = _df[['ApplicantIncome', 'LoanAmount', 'Credit_History']]

# ---------------------------
# Hitung percentiles (persis seperti Colab)
# ---------------------------
income_p90 = _df_fuzzy['ApplicantIncome'].quantile(0.90)
income_p10 = _df_fuzzy['ApplicantIncome'].quantile(0.10)

loan_p90 = _df_fuzzy['LoanAmount'].quantile(0.90)
loan_p10 = _df_fuzzy['LoanAmount'].quantile(0.10)

# Range fuzzy (dibulatkan + buffer sesuai Colab)
income_min = 0
income_max = int(income_p90 // 1000 * 1000 + 5000)

loan_min = 0
loan_max = int(loan_p90 + 200)

# ---------------------------
# Definisi variable fuzzy (persis seperti Colab)
# ---------------------------
income = ctrl.Antecedent(np.arange(income_min, income_max, 500), 'income')
loan   = ctrl.Antecedent(np.arange(loan_min, loan_max, 20), 'loan')
credit = ctrl.Antecedent(np.arange(0, 2, 1), 'credit')
approval = ctrl.Consequent(np.arange(0, 100, 1), 'approval')

# ---------------------------
# Membership functions (sama persis dengan Colab)
# ---------------------------

# Income
income['low'] = fuzz.trimf(income.universe, [income_min, income_min, income_p10])
income['medium'] = fuzz.trimf(income.universe, [income_p10 * 0.8, income_p90 * 0.5, income_p90])
income['high'] = fuzz.trimf(income.universe, [income_p90 * 0.7, income_max, income_max])

# Loan
loan['low'] = fuzz.trimf(loan.universe, [loan_min, loan_min, loan_p10])
loan['medium'] = fuzz.trimf(loan.universe, [loan_p10 * 0.8, loan_p90 * 0.5, loan_p90])
loan['high'] = fuzz.trimf(loan.universe, [loan_p90 * 0.7, loan_max, loan_max])

# Credit
credit['poor'] = fuzz.trimf(credit.universe, [0, 0, 1])
credit['good'] = fuzz.trimf(credit.universe, [0, 1, 1])

# Approval
approval['rejected'] = fuzz.trimf(approval.universe, [0, 0, 40])
approval['considered'] = fuzz.trimf(approval.universe, [30, 50, 70])
approval['approved'] = fuzz.trimf(approval.universe, [60, 100, 100])

# ---------------------------
# Rules (sama seperti Colab)
# ---------------------------
rules = [
    ctrl.Rule(income['high'] & loan['low'] & credit['good'], approval['approved']),
    ctrl.Rule(income['high'] & loan['medium'] & credit['good'], approval['approved']),
    ctrl.Rule(income['high'] & loan['high'] & credit['good'], approval['considered']),

    ctrl.Rule(income['medium'] & loan['low'] & credit['good'], approval['approved']),
    ctrl.Rule(income['medium'] & loan['medium'] & credit['good'], approval['considered']),
    ctrl.Rule(income['medium'] & loan['high'] & credit['good'], approval['rejected']),

    ctrl.Rule(income['low'] & loan['low'] & credit['good'], approval['considered']),
    ctrl.Rule(income['low'] & (loan['medium'] | loan['high']), approval['rejected']),

    ctrl.Rule(income['high'] & credit['poor'], approval['considered']),
    ctrl.Rule((income['medium'] | income['low']) & credit['poor'], approval['rejected'])
]

approval_ctrl = ctrl.ControlSystem(rules)

# ---------------------------
# Fungsi prediksi (SAFE untuk deploy: buat sim baru tiap kali)
# ---------------------------
def fuzzy_predict(income_val, loan_val, credit_val):
    """
    Ambil income (numeric), loan (numeric), credit (0/1 numeric).
    Mengembalikan nilai defuzzifikasi (0-100).
    """
    sim = ctrl.ControlSystemSimulation(approval_ctrl)
    sim.input['income'] = income_val
    sim.input['loan'] = loan_val
    sim.input['credit'] = credit_val
    sim.compute()
    return sim.output['approval']

# Wrapper untuk streamlit: terima "Baik"/"Buruk" lalu mapping
def predict_fuzzy_streamlit(pendapatan, pinjaman, riwayat_str):
    credit_val = 1 if str(riwayat_str).strip().lower() == "baik" else 0
    score = fuzzy_predict(pendapatan, pinjaman, credit_val)
    return score

# Interpretasi kategori (sama seperti Colab)
def interpret_output(score):
    if score < 40:
        return "DITOLAK ❌"
    elif 40 <= score < 60:
        return "PERLU PERTIMBANGAN ⚖️"
    else:
        return "DISETUJUI ✅"