# BMW Sales Analysis 2024

Dashboard sederhana berbasis Streamlit untuk analisis data penjualan BMW tahun 2024.

## File Utama

- `app.py`: aplikasi Streamlit.
- `requirements.txt`: daftar library.
- `data/bmw_salesData_2024.xlsx`: dataset Excel.

## Cara Menjalankan

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Buka aplikasi di:

```text
http://localhost:8501
```

## Isi Dashboard

- `Ringkasan Data`: preview dataset, statistik deskriptif, dan grafik distribusi.
- `Uji Statistik`: Chi-Square dan ANOVA.
- `Korelasi & Regresi`: heatmap korelasi dan regresi linear.
