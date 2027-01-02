# स्थानीय प्रशिक्षण मेट्रिक्स

SimpleTuner बाहरी सेवा के बिना प्रशिक्षण मेट्रिक्स लिख सकता है:

```json
{"report_to": "simpletuner"}
```

`report_to=simpletuner,wandb` जैसे comma-separated values से local tracker और external tracker साथ में चालू करें। यह सभी model families पर लागू है; DDP में केवल main process फाइलें लिखता है।

**Training Runs** सक्रिय workers से मिले प्रगति नमूने भी दिखाता है, जिनमें `report_to: none` वाले jobs शामिल हैं। loss, learning rate या throughput के लिए job चुनें। उपलब्ध होने पर सर्वर हाल के नमूने पाँच सेकंड के अंतराल पर रखता है। रन बढ़ने के साथ पुराने नमूने बड़े अंतराल पर रखे जाते हैं। सर्वर को दोबारा शुरू करने के बाद भी सहेजे गए नमूने उपलब्ध रहते हैं। रिपोर्ट, validation media और timestep distribution सहेजे गए environment आउटपुट से उपलब्ध रहते हैं।

## एनवायरनमेंट मर्ज करना

कतार में लगे और चल रहे जॉब पूरे होने के बाद **Environment → Model** में दो या अधिक सहेजे गए एनवायरनमेंट चुनें और **Merge** दबाएँ। तय करें कि कौन सा नाम रखना है। अगर आपने `default` चुना है तो उसी का नाम रहेगा। हर अलग सेटिंग के लिए शुरू में सबसे हाल में बदले गए एनवायरनमेंट का मान चुना जाता है, जिसमें **Not set** भी शामिल है। आप दूसरा मान चुन सकते हैं या **Edit** से उसे बदल सकते हैं। समान सेटिंग की समीक्षा ज़रूरी नहीं है।

**Merge** मूल कॉन्फ़िगरेशन का बैकअप WebUI की स्टेट डायरेक्टरी में `environment-merges/` के अंदर रखता है। सूची में केवल चुना हुआ एनवायरनमेंट रहता है। डेटालोडर के पथ नहीं बदलते। SimpleTuner चुने गए `output_dir` में स्थानीय इतिहास जोड़ता है, इंडेक्स किए गए वैलिडेशन मीडिया की कॉपी बनाता है और रिपोर्ट दोबारा तैयार करता है। आपके वर्कर रन अपने जॉब आईडी के साथ चुने हुए एनवायरनमेंट में दिखते हैं।

एनवायरनमेंट बनाने का क्रम देखने के लिए **Save each environment as a version** चुनें। **Version history** में हर मूल एनवायरनमेंट का नाम और उसे बनाने की तारीख दिखाई देती है। सबसे नया पहले आता है। इसमें रखे गए एनवायरनमेंट की मर्ज से पहले की सेटिंग भी शामिल हैं। आप किसी भी संस्करण की तुलना कर सकते हैं या उसे बहाल कर सकते हैं। इन संस्करणों के लिए `environment-merges/` के स्थानीय बैकअप संभालकर रखें। Git और Git Mirror वैकल्पिक हैं। मौजूदा Git कमिट भी इतिहास में दिखाई देते हैं।

चेकपॉइंट एक जगह लाने के लिए सहेजा हुआ `output_dir` चुनें और **Move outputs and checkpoints here** पर टिक करें। अन्यथा बाकी फ़ाइलें अपनी जगह पर रहेंगी। फ़ाइलें ले जाने के लिए एक ही फ़ाइल सिस्टम में आउटपुट रूट के अंतर्गत अलग-अलग स्थानीय डायरेक्टरी होनी चाहिए। एक जैसे नामों के अंत में प्रत्यय जुड़ता है। स्रोत मेट्रिक्स और वैलिडेशन मीडिया अपनी जगह पर रहते हैं।

## आउटपुट फाइलें

- `training_metrics.jsonl`: हर step के append-only scalar records।
- `training_metrics.json`: atomic run manifest, status और metric names।
- `validation_media.jsonl`: validation image, video और audio index।
- `timestep_distribution.jsonl`: `log_timestep_distribution` चालू होने पर ग्लोबल स्टेप के अनुसार दर्ज किए गए टाइमस्टेप सैंपल।
- `training_report.html`: बिना server के खुलने वाली self-contained report।

Resume पर records जोड़े जाते हैं। HTML relative media paths उपयोग करता है, इसलिए इसे output directory के साथ archive करें।

जब कोई tracker system telemetry native रूप से collect नहीं करता, SimpleTuner उस tracker के लिए CPU, memory, disk, network और GPU की numeric metrics लिखता है। WandB को छोड़ा जाता है क्योंकि उसका client host metrics पहले से report करता है।

## WebUI और API

**Metrics** में **Training Runs** खोलें। यहाँ step या minutes पर scalar, timestep distribution, हर step की validation gallery और offline report देख सकते हैं। **System** में **Machine** से orchestrator या उस worker को चुनें जिसे देखने की अनुमति है। अपडेट किए गए workers अपने heartbeat के साथ GPU रीडिंग और CPU व RAM का उपयोग भेजते हैं। GPU इतिहास हर मशीन के लिए अलग है। पेज पुरानी रीडिंग और अभी तक कोई नमूना न आने की स्थिति अलग दिखाता है।

**Training timings** में उपलब्ध होने पर, घड़ी से मापी गई नवीनतम स्टेप अवधि, औसत और रोलिंग स्टेप दरें, नमूना दर और शेष समय का अनुमान दिखता है। स्टेप की अवधि, स्टेप दरों और शेष समय के अनुमान में वैलिडेशन सैंपल बनाने और वैलिडेशन लॉस की गणना करने में लगा समय शामिल नहीं होता है। हर मान के साथ माप का स्टेप दिखता है। स्थानीय रन SimpleTuner ट्रैकर का इस्तेमाल करते हैं। मल्टी-नोड रन की रीडिंग रैंक 0 से आती हैं, अलग-अलग GPU से नहीं। पैनल मौजूदा टेलीमेट्री का इस्तेमाल करता है और प्रोफ़ाइलर चालू नहीं करता।

दो अलग-अलग प्रशिक्षण स्टेप पर वैलिडेशन सैंपल बनने के बाद **Median validation interval** में लगातार दो सैंपलिंग दौर पूरे होने के बीच लगे समय की माध्यिका दिखती है। प्रॉम्प्ट या आउटपुट कितने भी हों, हर स्टेप को एक बार गिना जाता है। प्रशिक्षण फिर से शुरू करने पर गणना नए सिरे से होती है।

सोर्स शार्ड कैश और डाउनलोड आँकड़ों वाले Webshart बिल्ड का इस्तेमाल करने वाले रिमोट डेटासेट के लिए, टाइमिंग के नीचे **Dataset runtime** खोलें। रैंक 0 से सेशन के कैश हिट, मिस और निकाले गए शार्ड, कारण के अनुसार भरने का समय और हाल के शार्ड की कुल डाउनलोड संख्या दिखती है। **carry over** कारण आस्पेक्ट बकेट शेड्यूलर से आता है। कैश मिस होने पर पूरे शार्ड की जगह सिर्फ़ एक रेंज पढ़ी जा सकती है।

Prometheus के लिए **Metrics → System** में **Workers** श्रेणी चालू करें। `/api/metrics/prometheus` उन workers के नवीनतम hardware और सक्रिय training नमूने देता है जिन्हें आप देख सकते हैं। मेट्रिक्स में `worker_id`, devices के लिए `gpu_index` और training के लिए `job_id` होता है। timestamp मेट्रिक्स आखिरी नमूना मिलने का समय बताते हैं। पुरानी hardware रीडिंग शामिल नहीं होतीं।

```text
GET /api/metrics/training/runs
GET /api/metrics/training/jobs/{job_id}
GET /api/metrics/training/runs/{environment}?max_points=2000&metric=train_loss
GET /api/metrics/training/runs/{environment}/media/{path}
GET /api/metrics/training/runs/{environment}/report
```

स्थानीय runs के API endpoints केवल configured environments की output directories पढ़ते हैं। छोटी archive के लिए `validation_image_format=webp` और `validation_image_quality=90` उपयोग करें; default PNG है।

JPEG XL में सेव करने के लिए `validation_image_format=jxl` सेट करें। `simpletuner[jxl]` एक्स्ट्रा इंस्टॉल करें और गैलरी या रिपोर्ट को ऐसे ब्राउज़र में खोलें जिसमें `image/jxl` सपोर्ट हो।
