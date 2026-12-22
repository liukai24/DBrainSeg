"""
This script visualizes the statistical information of brain regional volumes as a proportion of whole brain volume
for different datasets and segmentation methods.

Main functionalities:
1. For the Chinese1000 dataset:
   - Plots the relationship between age and the proportion of each brain region's volume (relative to whole brain),
     using both Freesurfer and our segmentation results.

2. For the HCP dataset:
   - For labeled samples, compares the brain region volume proportions from Freesurfer, our segmentation, and the ground-truth labels.
   - The x-axis shows log(ours/hcp) or log(label/hcp), and the y-axis shows density. Density plots are used to illustrate the distribution of these ratios, reflecting the deviation of different segmentation methods from Freesurfer.

Usage:
- The script expects precomputed statistical data for each dataset and method.
- Visualization results include age-related trend plots and comparative density distribution plots of regional volume proportions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import zscore
import matplotlib as mpl
mpl.rcParams['svg.fonttype'] = 'none'

####################### age analyze ############################
t1w_statistic = pd.read_csv('/data/structure_segmentation/source_data/t1w_volume_count_chinese1000.csv')
dwi_statistic = pd.read_csv('/data/structure_segmentation/source_data/dwi_volume_count_chinese1000.csv')
patient_info = pd.read_csv('/data/structure_segmentation/source_data/patient_info_chinese1000.csv')

t1w_statistic.columns = t1w_statistic.columns.str.strip().str.lower()
dwi_statistic.columns = dwi_statistic.columns.str.strip().str.lower()
patient_info.columns = patient_info.columns.str.strip().str.lower()

patient_info['age'] = patient_info['patient age'].apply(lambda x: int(x[:-1]))

merged_data_t1w = pd.merge(t1w_statistic, patient_info, left_on='subject_id', right_on='subject')
merged_data_dwi = pd.merge(dwi_statistic, patient_info, left_on='subject_id', right_on='subject')

LABEL_REAL_MAP = {
    '3rd_ventricle': '3rd Ventricle',
    '4th_ventricle': '4th Ventricle',
    'brainstem': 'Brainstem',
    'left_accumbens': 'L Accumbens',
    'right_accumbens': 'R Accumbens',
    'left_amygdala': 'L Amygdala',
    'right_amygdala': 'R Amygdala',
    'left_caudate': 'L Caudate',
    'right_caudate': 'R Caudate',
    'left_cerebellum_gm': 'L Cerebellum GM',
    'right_cerebellum_gm': 'R Cerebellum GM',
    'left_cerebellum_wm': 'L Cerebellum WM',
    'right_cerebellum_wm': 'R Cerebellum WM',
    'left_hippocampus': 'L Hippocampus',
    'right_hippocampus': 'R Hippocampus',
    'left_lateral_ventricle': 'L Lateral Ventricle',
    'right_lateral_ventricle': 'R Lateral Ventricle',
    'left_pallidum': 'L Pallidum',
    'right_pallidum': 'R Pallidum',
    'left_putamen': 'L Putamen',
    'right_putamen': 'R Putamen',
    'left_thalamus': 'L Thalamus',
    'right_thalamus': 'R Thalamus'
}

desired_order = [
    '3rd_ventricle', '4th_ventricle', 'brainstem',
    'left_accumbens', 'right_accumbens',
    'left_amygdala', 'right_amygdala',
    'left_caudate', 'right_caudate',
    'left_cerebellum_gm', 'right_cerebellum_gm',
    'left_cerebellum_wm', 'right_cerebellum_wm',
    'left_hippocampus', 'right_hippocampus',
    'left_lateral_ventricle', 'right_lateral_ventricle',
    'left_pallidum', 'right_pallidum',
    'left_putamen', 'right_putamen',
    'left_thalamus', 'right_thalamus'
]

volume_columns = desired_order

log_volumes_t1w = np.log(merged_data_t1w[volume_columns])
log_volumes_dwi = np.log(merged_data_dwi[volume_columns])

z_scores_t1w = np.abs(zscore(log_volumes_t1w))
filtered_data_t1w = merged_data_t1w[(z_scores_t1w < 3).all(axis=1)]
z_scores_dwi = np.abs(zscore(log_volumes_dwi))
filtered_data_dwi = merged_data_dwi[(z_scores_dwi < 3).all(axis=1)]

log_volumes_filtered_t1w = np.log(filtered_data_t1w[volume_columns])
log_volumes_filtered_dwi = np.log(filtered_data_dwi[volume_columns])

all_keys = [k for k in volume_columns]
num_keys = len(all_keys)

num_cols = 6
num_rows = (num_keys + num_cols - 1) // num_cols

fig, axes = plt.subplots(nrows=num_rows, ncols=num_cols,
                         figsize=(7.09, 4),
                         sharex=False, sharey=False)

axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

cmap = plt.cm.get_cmap('tab10')
color_ours = cmap(0)
color_t1w = cmap(1)

window = 5
min_samples = 10
age_min = min(filtered_data_t1w['age'].min(), filtered_data_dwi['age'].min())
age_max = max(filtered_data_t1w['age'].max(), filtered_data_dwi['age'].max())
age_range = np.arange(age_min, age_max + 1)

for i, key in enumerate(all_keys):
    ax = axes[i]
    means_dwi, stds_dwi, ages_dwi = [], [], []
    for center in age_range:
        mask = (filtered_data_dwi['age'] >= center - window) & (filtered_data_dwi['age'] <= center + window)
        vals = log_volumes_filtered_dwi.loc[mask, key]
        if len(vals) >= min_samples:
            means_dwi.append(vals.mean())
            stds_dwi.append(vals.std())
            ages_dwi.append(center)
    if means_dwi:
        means_dwi = np.array(means_dwi)
        stds_dwi = np.array(stds_dwi)
        ages_dwi = np.array(ages_dwi)
        ax.plot(ages_dwi, means_dwi, color=color_ours, lw=1.5, alpha=0.9, label='Ours mean', zorder=2)
        ax.fill_between(ages_dwi, means_dwi-stds_dwi, means_dwi+stds_dwi,
                        color=color_ours, alpha=0.18, label='Ours ±1SD', zorder=2)

    means_t1w, stds_t1w, ages_t1w = [], [], []
    for center in age_range:
        mask = (filtered_data_t1w['age'] >= center - window) & (filtered_data_t1w['age'] <= center + window)
        vals = log_volumes_filtered_t1w.loc[mask, key]
        if len(vals) >= min_samples:
            means_t1w.append(vals.mean())
            stds_t1w.append(vals.std())
            ages_t1w.append(center)
    if means_t1w:
        means_t1w = np.array(means_t1w)
        stds_t1w = np.array(stds_t1w)
        ages_t1w = np.array(ages_t1w)
        ax.plot(ages_t1w, means_t1w, color=color_t1w, lw=1.5, alpha=0.9, label='T1w mean', zorder=2)
        ax.fill_between(ages_t1w, means_t1w-stds_t1w, means_t1w+stds_t1w,
                        color=color_t1w, alpha=0.18, label='T1w ±1SD', zorder=2)
    ax.set_title(LABEL_REAL_MAP.get(key, key), fontsize=6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='both', length=3, width=0.8, labelsize=6)
    xticks = [20, 40, 60]
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(x) for x in xticks], fontsize=6)

for j in range(i + 1, len(axes)):
    axes[j].axis('off')

fig.text(0.5, 0.02, "Age (years)", ha='center', va='center', fontsize=6)
fig.text(0.05, 0.5, "log(Volume, mm³)", ha='center', va='center', rotation='vertical', fontsize=5)

lines = [
    plt.Line2D([0], [0], color=color_ours, lw=1.5, label='ours'),
    plt.Line2D([0], [0], color=color_t1w, lw=1.5, label='T1w'),
]
fig.legend(handles=lines, loc='upper center', ncol=2, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 1.01))

plt.tight_layout(rect=[0.05, 0.05, 1, 0.97])

plt.savefig("/results/structure_segmentation/age_variance.png", bbox_inches='tight')
plt.show()

################# volume difference analyze ###########################
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
import matplotlib as mpl
mpl.rcParams['svg.fonttype'] = 'none'

df = pd.read_csv("/data/structure_segmentation/source_data/t1w_volume_count_hcp.csv")
t1w_result = df.to_dict(orient='list')
df = pd.read_csv("/data/structure_segmentation/source_data/dwi_volume_count_hcp.csv")
dwi_result = df.to_dict(orient='list')
df = pd.read_csv("/data/structure_segmentation/source_data/manual_volume_count_hcpmanual.csv")
manual_result = df.to_dict(orient='list')
df = pd.read_csv("/data/structure_segmentation/source_data/t1w_volume_count_hcpmanual.csv")
free_result = df.to_dict(orient='list')

LABEL_REAL_MAP = {
    "left_lateral_ventricle": "Left Lateral Ventricle",
    "left_cerebellum_wm": "Left Cerebellum WM",
    "left_cerebellum_gm": "Left Cerebellum GM",
    "left_thalamus": "Left Thalamus",
    "left_caudate": "Left Caudate",
    "left_putamen": "Left Putamen",
    "left_pallidum": "Left Pallidum",
    "3rd_ventricle": "3rd Ventricle",
    "4th_ventricle": "4th Ventricle",
    "brainstem": "Brainstem",
    "left_hippocampus": "Left Hippocampus",
    "left_amygdala": "Left Amygdala",
    "left_accumbens": "Left Accumbens",
    "right_lateral_ventricle": "Right Lateral Ventricle",
    "right_cerebellum_wm": "Right Cerebellum WM",
    "right_cerebellum_gm": "Right Cerebellum GM",
    "right_thalamus": "Right Thalamus",
    "right_caudate": "Right Caudate",
    "right_putamen": "Right Putamen",
    "right_pallidum": "Right Pallidum",
    "right_hippocampus": "Right Hippocampus",
    "right_amygdala": "Right Amygdala",
    "right_accumbens": "Right Accumbens"
}

desired_order = [
    '3rd_ventricle', '4th_ventricle', 'brainstem',
    'left_accumbens', 'right_accumbens',
    'left_amygdala', 'right_amygdala',
    'left_caudate', 'right_caudate',
    'left_cerebellum_gm', 'right_cerebellum_gm',
    'left_cerebellum_wm', 'right_cerebellum_wm',
    'left_hippocampus', 'right_hippocampus',
    'left_lateral_ventricle', 'right_lateral_ventricle',
    'left_pallidum', 'right_pallidum',
    'left_putamen', 'right_putamen',
    'left_thalamus', 'right_thalamus'
]

all_keys = [k for k in desired_order if k in t1w_result]
num_keys = len(all_keys)

num_cols = 6
num_rows = (num_keys + num_cols - 1) // num_cols

fig, axes = plt.subplots(nrows=num_rows, ncols=num_cols,
                         figsize=(7.09, 4),
                         sharex=False, sharey=False)

axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

cmap = plt.cm.get_cmap('tab10')
color1 = cmap(0)
color2 = cmap(1)

for i, key in enumerate(all_keys):
    ax = axes[i]

    t1_list_1 = np.array(t1w_result[key])
    dwi_list_1 = np.array(dwi_result[key])
    ratio_1 = dwi_list_1 / t1_list_1
    log_ratio_1 = np.log(ratio_1)
    kde_1 = gaussian_kde(log_ratio_1)
    x = np.linspace(-1, 1, 1000)
    y_1 = kde_1(x)

    t1_list_2 = np.array(free_result[key])
    dwi_list_2 = np.array(manual_result[key])
    ratio_2 = dwi_list_2 / t1_list_2
    log_ratio_2 = np.log(ratio_2)
    kde_2 = gaussian_kde(log_ratio_2)
    y_2 = kde_2(x)

    ax.plot(x, y_1, color=color1, linewidth=1.5, alpha=0.7, label='DWI/Freesurfer')
    ax.fill_between(x, y_1, color=color1, alpha=0.3)
    ax.plot(x, y_2, color=color2, linewidth=1.5, alpha=0.7, label='Manual/Freesurfer')
    ax.fill_between(x, y_2, color=color2, alpha=0.3)

    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1)
    ax.set_title(LABEL_REAL_MAP[key], fontsize=6)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.tick_params(axis='both', which='both', length=3, width=0.8, labelsize=6)
    ax.set_xticks(np.linspace(-1, 1, 3))
    ax.set_yticks(np.linspace(0, 9, 3))

for j in range(i + 1, len(axes)):
    axes[j].axis('off')

fig.text(0.5, 0.02, "Log(Volume ratio: segmentation / reference)", ha='center', va='center', fontsize=6)
fig.text(0.05, 0.5, "Probability density", ha='center', va='center', rotation='vertical', fontsize=6)

lines = [
    plt.Line2D([0], [0], color=color1, lw=1.5, alpha=0.7, label='ours / Freesurfer'),
    plt.Line2D([0], [0], color=color2, lw=1.5, alpha=0.7, label='manual / Freesurfer')
]
fig.legend(handles=lines, loc='upper center', ncol=2, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 1.01))

plt.tight_layout(rect=[0.05, 0.05, 1, 0.97])
plt.savefig("/results/structure_segmentation/volume_difference.png", bbox_inches='tight')
