# Product gap backlog — Sate Mazandaran Gas

این backlog بر اساس پرسشنامه پروژه FO-RND-03، وضعیت مخزن در ۱۴۰۵/۰۹/۱۶ و اجرای واقعی GitHub Actions تهیه شده است. وضعیت پیاده‌سازی‌شده به معنی اعتبارسنجی صنعتی یا تأیید کارفرما نیست.

## P0 — موانع اعتبارسنجی و قابلیت اتکا

| ID | موضوع | وضعیت مشاهده‌شده | اقدام تکمیلی | معیار خروج |
|---|---|---|---|---|
| P0-01 | سلامت CI مصنوعی | آموزش و تولید داده اجرا می‌شود؛ اما مدل در ۶ دسامبر ۲۰۲۶ Macro-F1=0.046، Recall ترک=0 و Precision بدون‌عیب=0 گرفت و job به‌علت معیار کیفی شکست خورد. | تفکیک smoke-test از دروازه کیفیت؛ تغییر در PR #1 | CI فقط در صورت بارگذاری مدل و اجرای موفق مسیرها سبز شود؛ معیار BRS جداگانه گزارش شود. |
| P0-02 | امنیت CI | Trivy action با tag نامعتبر 0.20.0 اجرا نمی‌شود؛ Bandit فرمت SARIF پشتیبانی نمی‌کند و فایل SARIF ساخته نمی‌شود. | اصلاح workflow امنیتی و artifact کردن گزارش Bandit | اجرای کامل secret scan، Bandit و Trivy و ثبت artifact؛ یافته‌ها triage شوند. |
| P0-03 | منبع واقعی داده | کاتالوگ موردنیاز downloader در main موجود نبود؛ هیچ تصویر واقعی در repo نیست. | اضافه شدن catalog در PR #1؛ دریافت و ثبت داده در فضای محلی/محرمانه با manifest و checksum | حداقل یک benchmark مجاز دریافت، پروفایل، provenance و split مستند داشته باشد. |
| P0-04 | taxonomy | محصول ۶ کلاس هدف دارد؛ RIAWELC چهار کلاس دارد و lack_of_penetration در taxonomy فعلی مقصد مستقل ندارد. | تصویب canonical taxonomy و crosswalk توسط کارشناس NDT Level III | نسخه taxonomy و crosswalk امضاشده؛ بدون ادغام حدسی کلاس‌ها. |
| P0-05 | ثبت بازبینی کارشناس | API endpoint /review فقط شناسه تصادفی می‌سازد و پاسخ queued می‌دهد؛ رکورد را در DB یا JSONL پایدار نمی‌کند، درحالی‌که feedback loop فایل JSONL می‌خواند. | پیاده‌سازی persistence (SQLite برای POC یا PostgreSQL برای pilot)، schema، reviewer identity، timestamp، corrected label، reason و audit trail | POST /review رکورد durable بسازد؛ GET/export مجاز و تست restart/recovery داشته باشد. |
| P0-06 | داده کارفرما | BRS تحویل داده مجاز، گزارش NDT، برچسب و معیار پذیرش را فرض کرده است؛ در مخزن مدرکی از دریافت آنها نیست. | توافق‌نامه داده، security protocol و دریافت نمونه نماینده | dataset card و intake checklist تکمیل و مورد تأیید کارفرما باشد. |

## P1 — شکاف قابلیت محصول و پایلوت

| ID | موضوع | اقدام | معیار خروج |
|---|---|---|---|
| P1-01 | طبقه‌بندی در برابر تشخیص مکانی | مدل فعلی classification است؛ برای محل عیب باید bbox/mask کارشناسی و detector/segmenter اضافه شود. | دمو localization با ground truth و mAP/IoU مناسب |
| P1-02 | کنترل کیفیت ورودی | اعتبارسنجی رزولوشن، dynamic range، orientation، modality، DICOM metadata و کیفیت digitization | گزارش QC و fail-safe برای ورودی نامعتبر |
| P1-03 | ارزیابی تعمیم | split بر اساس weld/segment/project/device/time و external holdout | گزارش class-wise metrics و confidence intervals |
| P1-04 | امنیت برنامه | API_KEY اختیاری است و در حالت خالی auth خاموش می‌شود؛ RBAC واقعی و هویت بازرس در API فعلی کامل نیست. | احراز هویت اجباری در staging/pilot، RBAC، TLS، secret rotation و audit |
| P1-05 | داشبورد | اتصال end-to-end به API، persistence بازبینی، فیلتر پروژه/خط/تاریخ، گزارش قابل امضا | سناریوی کارشناس از upload تا adjudication و export تست شود |
| P1-06 | MLOps | اتصال واقعی drift و feedback به retraining نیازمند ورودی‌های پایدار و policy است. | MLflow registry approval gates، drift baseline، rollback و retraining approval |
| P1-07 | استقرار | Compose/K8s/Helm/Terraform scaffold وجود دارد؛ محیط واقعی و secrets/storage/backup باید با IT کارفرما تست شود. | pilot environment، restore drill، load/security test |

## P2 — توسعه صنعتی و مقیاس‌پذیری
- افزودن مدل detection/segmentation فقط پس از تکمیل داده‌های bbox/mask.
- Calibration و uncertainty estimation؛ ارجاع نمونه‌های کم‌اطمینان به متخصص.
- ONNX/TensorRT یا quantization فقط پس از benchmark روی سخت‌افزار هدف.
- گزارش‌های ممیزی، نسخه‌بندی مدل و data lineage برای هر نتیجه.
- آزمون چندمرکزی و monitoring drift بر اساس نوع دستگاه و رویه بازرسی.

## ترتیب پیشنهادی اجرای مشترک
1. بستن CI و security pipeline (PR #1 و اصلاحات مرتبط).
2. دانلود benchmark مجاز و اجرای baseline واقعی؛ هم‌زمان تصویب taxonomy.
3. طراحی و پیاده‌سازی پایگاه ثبت review/audit.
4. دریافت داده واقعی کارفرما و برچسب‌گذاری دوگانه.
5. ارتقای مدل از classification به localization در صورت نیاز کارفرما.
6. اجرای pilot کنترل‌شده و گردآوری شواهد بلوغ.

## ملاحظات استاندارد
پرسشنامه پروژه API 1104، ASME Section V/VIII و ASME B31.3 را نام می‌برد. با توجه به دامنه خطوط انتقال/توزیع گاز، applicability و نسخه استانداردها باید با مهندسی کارفرما بازبینی شود؛ هر استاندارد تکمیلی مانند ASME B31.8 فقط پس از تأیید رسمی کارفرما به baseline تبدیل شود.