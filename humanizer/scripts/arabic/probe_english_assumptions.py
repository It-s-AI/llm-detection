from humanizer_eval.gates import judges, meaning, normalize
from humanizer_eval.pool import clean, cluster, metadata

a = (
    "تُعدّ المياه من أهم الموارد الطبيعية في العالم العربي. وقد أدى النمو السكاني إلى زيادة الطلب عليها؟ لذلك يجب على الحكومات وضع خطط فعالة لإدارتها. "
    * 12
)
b = (
    "يشهد قطاع التعليم في المنطقة تحولات كبيرة خلال العقد الأخير. وتسعى الجامعات إلى تطوير مناهجها بما يتوافق مع سوق العمل. "
    * 12
)
print("dedupe key equal:", clean._dedupe_key(a) == clean._dedupe_key(b))
print("shingles:", clean._shingles(a, 5))
d = clean.Deduplicator()
print("dedup a:", d.check_and_add(a), "dedup b:", d.check_and_add(b))
print("check_quality:", clean.check_quality(a))
print("lang:", clean.detect_language(a))
print("split_sentences pool:", len(clean.split_sentences(a)))
print("split_sentences meaning:", len(meaning.split_sentences(a)))
print("register_score:", metadata.register_score(a))
print("same_spot:", judges._same_spot("المياه من أهم الموارد", "المياه من أهم الموارد"))
print("words:", len(a.split()), "chars:", len(a))
print("caps ratios:", len(cluster.capitalization_ratios([a, b])))
try:
    import numpy as np

    print(cluster.cluster_terms([a, b] * 10, np.array([0, 1] * 10)))
except Exception as e:
    print("cluster_terms err:", type(e).__name__, e)
print(
    "normalize en vs ar:",
    normalize.normalize("المـــياه تُعدّ")[0],
    "|",
    normalize.normalize("المـــياه تُعدّ", lang="ar")[0],
)
