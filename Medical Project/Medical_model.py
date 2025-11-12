import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler,LabelEncoder

dframe = pd.read_csv("healthcare_dataset.csv", nrows=5000)

subset = dframe.iloc[:1000] # get limited data

# Dữ liệu cần thiết
subset_selected = subset[['Age','Gender','Blood Type','Medical Condition','Billing Amount','Admission Type']].copy()
subset_selected_filtered = subset_selected[(subset_selected['Admission Type'] != 'Emergency')].copy()
subset_selected_filtered['Billing Amount'] = subset_selected_filtered['Billing Amount'].round().astype(int)

# Encoder data
le = LabelEncoder()
for col in ['Gender', 'Blood Type', 'Medical Condition','Admission Type']:
    subset_selected_filtered[col] = le.fit_transform(subset_selected_filtered[col])

# StandardScaler
scaler = StandardScaler()
data_scaled = scaler.fit_transform(subset_selected_filtered)

#KMeans
kmeans = KMeans(n_clusters = 3, random_state = 42)
subset_selected_filtered['cluster'] = kmeans.fit_predict(data_scaled)

print(subset_selected_filtered[['Age','cluster']].head(10))

# Biểu đồ phân tán mô tả thông tin
for label in sorted(subset_selected_filtered['cluster'].unique()):
    cluster_data = subset_selected_filtered[subset_selected_filtered['cluster'] == label]
    plt.scatter(cluster_data['Age'], cluster_data['Billing Amount'],label=f'Nhóm {label}')
plt.title('Biểu đồ bệnh nhân dựa theo tuổi tác và chi phí')
plt.xlabel('Age')
plt.ylabel('Billing Amount')
plt.legend()
plt.show()









