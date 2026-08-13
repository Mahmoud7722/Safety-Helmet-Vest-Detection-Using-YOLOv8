# PPE Detection - Deployment

## تشغيل التطبيق محلياً

1. تثبيت المكتبات:
```
pip install -r requirements.txt
```

2. تشغيل التطبيق:
```
streamlit run app.py
```

3. هيفتح تلقائي على المتصفح على `http://localhost:8501`

## الملفات
- `app.py` — تطبيق Streamlit (رفع صورة/فيديو + عرض النتيجة بالـ bounding boxes)
- `best.pt` — أوزان الموديل المدرب (YOLOv8n, Classes: Helmet, Vest)
- `requirements.txt` — المكتبات المطلوبة
