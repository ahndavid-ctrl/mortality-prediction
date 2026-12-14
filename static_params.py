ILEC_DATA_FILEPATH = "ilec_2009_2018.parquet"
OUTPUT_DIR = "output"

COUNT_RESULT_FILENAME = "count_model_results.csv"
AMOUNT_RESULT_FILENAME = "amount_model_results.csv"
COEFFICIENTS_FILENAME = "model_coefficients.csv"

EXPECTED_TABLE = "2015VBT"

LOAD_COLS = [
    "Observation_Year",
    "Gender",
    "Smoker_Status",
    "Preferred_Indicator",
    "Insurance_Plan",
    "SOA_Post_level_Term_Indicator",
    "SOA_Guaranteed_Level_Term_Period",
    "Issue_Age",
    "Issue_Year",
    "Attained_Age",
    "Duration",
    "Age_Basis",
    "Face_Amount_Band",
    "Number_Of_Deaths",
    "Death_Claim_Amount",
    "Policies_Exposed",
    "Amount_Exposed",
    f"Expected_Death_QX{EXPECTED_TABLE}_by_Policy",
    f"Expected_Death_QX{EXPECTED_TABLE}_by_Amount",
]

STRING_COLS = [
    "Gender",
    "Smoker_Status",
    "Insurance_Plan",
    "SOA_Post_level_Term_Indicator",
    "SOA_Guaranteed_Level_Term_Period",
    "Age_Basis",
    "Face_Amount_Band",
]

RENAME_COLS = {
    "Number_Of_Deaths": "Deaths",
    "Death_Claim_Amount": "Claim_Amount",
    f"Expected_Death_QX{EXPECTED_TABLE}_by_Policy": "Expected_Deaths",
    f"Expected_Death_QX{EXPECTED_TABLE}_by_Amount": "Expected_Amount",
}

SMOKER_MAP = {"NonSmoker": "NS", "Smoker": "SM", "Unknown": "Unknown", "UNKNOWN": "Unknown"}

UW_CLASS_LEVELS = ["NS Pref", "NS Std", "SM Pref", "SM Std", "Unknown"]

PLAN_LT_MAP = {
    ("Term", "Within Level Term"): "Term Level",
    ("Term", "Post Level Term"): "Term Post-Level",
    ("Term", "Not Level Term"): "Term Not Level",
    ("Term", "Unknown Level Term Period"): "Term Unknown LTP",
}
PLAN_LT_LEVELS = ["Perm", "Term Level", "Term Post-Level", "Term Not Level", "Term Unknown LTP",
                  "UL", "ULSG", "VL", "VLSG", "Other"]

FACE_BAND_MAP = {
    "1-9999": "01 <10K",
    "10000-24999": "02 10K-25K",
    "25000-49999": "03 25K-50K",
    "50000-99999": "04 50K-100K",
    "100000-249999": "05 100K-250K",
    "250000-499999": "06 250K-500K",
    "500000-999999": "07 500K-1M",
    "1000000-2499999": "08 1M-2.5M",
    "2500000-4999999": "09 2.5M+",
    "5000000-9999999": "09 2.5M+",
    "10000000+": "09 2.5M+",
}

ATT_AGE_BINS = [-1, 17, 24, 34, 44, 54, 64, 74, 84, 94, 200]
ATT_AGE_LABELS = ["00-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75-84", "85-94", "95+"]

DURATION_BINS = [0, 1, 2, 3, 5, 10, 15, 20, 25, 1000]
DURATION_LABELS = ["01", "02", "03", "04-05", "06-10", "11-15", "16-20", "21-25", "26+"]

ISSUE_AGE_BINS = [-1, 17, 29, 39, 49, 59, 69, 200]
ISSUE_AGE_LABELS = ["00-17", "18-29", "30-39", "40-49", "50-59", "60-69", "70+"]

ISSUE_ERA_BINS = [0, 1979, 1989, 1999, 2004, 2009, 3000]
ISSUE_ERA_LABELS = ["<1980", "1980-89", "1990-99", "2000-04", "2005-09", "2010+"]

LTP_MAP = {
    "5 yr guaranteed": "05 yr",
    "10 yr guaranteed": "10 yr",
    "15 yr guaranteed": "15 yr",
    "20 yr guaranteed": "20 yr",
    "25 yr guaranteed": "25 yr",
    "30 yr guaranteed": "30 yr",
    "Not Level Term": "Not Level Term",
    "Unknown": "Unknown",
    "N/A (Not Term)": "N/A (Not Term)",
}
LTP_LEVELS = ["N/A (Not Term)", "05 yr", "10 yr", "15 yr", "20 yr", "25 yr", "30 yr", "Not Level Term", "Unknown"]

PIVOT_INDEX_COLS = [
    "Observation_Year",
    "Gender",
    "uw_class",          # smoker x preferred
    "plan_lt",           # plan x level-term status
    "att_age_band",
    "duration_band",
    "face_band",
    "Age_Basis",         # ALB / ANB
    "issue_age_band",
    "issue_era",         # issue year band
    "level_term_period", # guaranteed level term period (Term)
]

PIVOT_INDEX_COLS_SEL = [
    "Observation_Year",
    "Gender",
    "uw_class",
    "plan_lt",
    "att_age_band",
    "duration_band",
    "face_band",
    "Age_Basis",         # ALB / ANB
]

PIVOT_VALUE_COLS = [
    "Deaths",
    "Expected_Deaths",
    "Claim_Amount",
    "Expected_Amount",
    "Policies_Exposed",
    "Amount_Exposed",
]

SPLIT_YEAR_COL = "Observation_Year"

COHORT_COLS = ["plan_lt", "uw_class", "Gender"]
AP_SEGMENT_COLS = [SPLIT_YEAR_COL] + COHORT_COLS + ["att_age_band", "duration_band", "face_band"]

EXPORT_COLS = ["Split"] + PIVOT_INDEX_COLS_SEL + PIVOT_VALUE_COLS
