# تحلیل شکاف داده و اعتبارسنجی مدل

## 1. وضعیت مخزن در زمان این بازبینی
- شاخه اصلی دارای pipeline تولید داده مصنوعی، آموزش، ارزیابی، API، داشبورد و MLOps است.
- مسیرهای `data/raw`، `data/processed` و `data/synthetic` در Git فقط placeholder دارند؛ هیچ تصویر واقعی در commit فعلی ثبت نشده است.
- `data/raw/sources.yaml` که اسکریپت دانلود به آن وابسته است در شاخه اصلی وجود نداشت؛ این commit آن را اضافه می‌کند.
- داده داخلی شرکت گاز مازندران باید از کارفرما و با مجوز مکتوب دریافت شود؛ از وب قابل جایگزینی نیست.

## 2. ناسازگاری taxonomy

| فرهنگ هدف فعلی محصول | RIAWELC | وضعیت نگاشت |
|---|---|---|
| no_defect | no defect | تطبیق مفهومی؛ تأیید NDT لازم |
| porosity | porosity | تطبیق مفهومی؛ تأیید NDT لازم |
| crack | crack | تطبیق مفهومی؛ تأیید NDT لازم |
| lack_of_fusion | — | در RIAWELC موجود نیست |
| undercut | — | در RIAWELC موجود نیست |
| slag_inclusion | — | در RIAWELC موجود نیست |
| — | lack_of_penetration | در taxonomy هدف فعلی کلاس مستقل ندارد |

**ممنوع:** lack_of_penetration را خودکار معادل lack_of_fusion نگیرید. این دو برچسب از نظر تعریف و شواهد تصویری یکی فرض نمی‌شوند. ابتدا taxonomy با کارشناس Level III و کارفرما تصویب شود.

## 3. پیشنهاد معماری داده
1. داده خام هر منبع در namespace جدا بماند؛ source_id، dataset_version، license_evidence و checksum ثبت شود.
2. taxonomy canonical نسخه‌دار تعریف شود؛ نگاشت منبع به taxonomy فقط با سند adjudication انجام شود.
3. برای RIAWELC یک benchmark چهارکلاسه مستقل نگه دارید؛ نتایج آن را با ارزیابی شش‌کلاسه داده داخلی مخلوط نکنید.
4. split بر اساس weld/record/project باشد، نه تصویر یا crop تصادفی.
5. آزمون نهایی شامل external holdout از دستگاه/پروژه/بازه زمانی مستقل باشد.
6. برای localization، bounding box یا mask کارشناسی لازم است؛ classification patch به‌تنهایی localization را اثبات نمی‌کند.

## 4. بسته داده موردنیاز از کارفرما
- تصاویر رادیوگرافی اصلی و نسخه دیجیتال، نوع دستگاه، پارامترهای acquisition و کیفیت digitization.
- گزارش NDT، procedure/revision، معیار پذیرش و نتیجه نهایی جوش.
- metadata حداقلی: weld_id مستعار، project/segment مستعار، تاریخ، ضخامت/جنس در صورت مجاز بودن، modality و device_id.
- دو برچسب‌گذار مستقل (Level II/III) و adjudicator برای موارد اختلاف.
- مجوز استفاده پژوهشی/آموزشی/تجاری، محل نگهداری، مدت retention و مجوز خروجی مدل.

## 5. معیارهای گزارش
Macro-F1، class-wise precision/recall، به‌ویژه recall ترک، confusion matrix، calibration، PR-AUC، latency روی سخت‌افزار هدف، نرخ ارجاع به کارشناس، inter-rater Cohen's kappa و تحلیل false negative. آستانه‌های BRS اهداف اولیه‌اند و فقط روی مجموعه آزمون مستقل و داده نماینده کارفرما قابل داوری‌اند.

## 6. گیت‌های پیش از ادعای بلوغ صنعتی
- G1: taxonomy و labeling protocol امضاشده.
- G2: مجوز و provenance تمام داده‌ها ثبت شده.
- G3: داده واقعی کارفرما و external holdout مستقل موجود.
- G4: آزمون گروهی بدون leakage و تحلیل خطای بحرانی تکمیل.
- G5: workflow کارشناس، audit trail، security و backup/restore تست شده.
- G6: پایلوت کنترل‌شده در محیط مرتبط و گزارش تأییدشده کارفرما.
