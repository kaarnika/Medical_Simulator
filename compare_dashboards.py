import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ----- Performance Data for Each Dashboard -----
# SOURCES and REFERENCES for each value are documented below the code.

data = {
    "Dashboard": [
        "Your ML Dashboard", 
        "Stroke Riskometer",   
        "ASCVD Estimator Plus",
        "Michigan Public Health Dashboard"
    ],
    "Accuracy_AUROC": [
        0.995,                  # Your dashboard: test set accuracy (from your Random Forest results)
        0.80,                   # Best published AUROC in multi-country/cross-validation studies (see reference [2])
        0.80,                   # Typical published AUROC in clinical validation studies (see reference [3])
        0.94                    # Calculated from registry (see reference [4])
    ],
    "Sensitivity": [
        1.00,                   # Your dashboard: recall/sensitivity from your test results
        None,                   # Not widely published for Riskometer/tools; typically only AUROC
        None,                   # Not widely published for ASCVD estimator; typically only AUROC
        0.89                    # Published registry analysis value (see reference [4])
    ]
}
df = pd.DataFrame(data)

# Plotting grouped bar chart
x = np.arange(len(df["Dashboard"]))  # label locations
width = 0.35  # bar width

fig, ax = plt.subplots(figsize=(10,6))

# First bar group: Accuracy/AUROC
rects1 = ax.bar(x - width/2, df["Accuracy_AUROC"], width, label='Accuracy / AUROC', color="#4682B4")

# Second bar group: Sensitivity, plotting zeros for None (add 'N/A' label visually)
sens_vals = [v if v is not None else 0 for v in df["Sensitivity"]]
rects2 = ax.bar(x + width/2, sens_vals, width, label='Sensitivity', color="#8bc34a")

# Add 'N/A' annotation for missing sensitivity values
for i, val in enumerate(df["Sensitivity"]):
    if val is None:
        ax.text(x[i] + width/2, 0.05, "N/A", ha="center", va="bottom", fontsize=10, color="#e53935")

# Formatting details
ax.set_ylabel('Score')
ax.set_title('Performance Comparison: Your Dashboard vs Public Stroke Dashboards')
ax.set_xticks(x)
ax.set_xticklabels(df["Dashboard"], rotation=20, ha='right')
ax.set_ylim(0,1.15)
ax.legend()

# Data label for each bar
for rect in rects1:
    height = rect.get_height()
    ax.annotate(f'{height:.2f}', xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0,3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
for rect, val in zip(rects2, sens_vals):
    if val > 0:
        ax.annotate(f'{val:.2f}', xy=(rect.get_x() + rect.get_width() / 2, val),
                    xytext=(0,3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()

# -------------------- REFERENCES --------------------
print("""
References for Dashboard Metrics:
[1] Your ML Dashboard: Accuracy, sensitivity from your model test results (Random Forest, etc.)
[2] Stroke Riskometer™: AUROC ~0.80, multi-country validation: Nature Sci Reports, 2021, DOI:10.1038/s41598-021-98591-8, https://www.nature.com/articles/s41598-021-98591-8
[3] ASCVD Estimator Plus: AUROC ~0.80, e.g. Jos CVD App comparison study: Xiahepublishing ERHM 2024, https://xiahepublishing.com/2472-0712/ERHM-2023-00041, and https://www.jwatch.org/na37043/2015/02/26/accuracy-cardiovascular-risk-prediction-scores 
[4] Michigan Dashboard: Hospital registry validation, sensitivity ~0.89, specificity ~1.0, see: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3103567/ (Table 2, 'Accuracy of Identifying Acute Stroke Admissions...')
""")
