# Cloud Training System

> **Status:** Experimental
>
> **Available in:** Web UI (Cloud tab)

SimpleTuner का cloud training system आपको अपने खुद के infrastructure सेट किए बिना cloud GPU providers पर training jobs चलाने देता है। यह सिस्टम pluggable है, जिससे समय के साथ कई providers जोड़े जा सकते हैं।

## Overview

Cloud training system प्रदान करता है:

- **Unified job tracking** - local और cloud दोनों training jobs को एक जगह ट्रैक करें
- **Automatic data packaging** - local datasets अपने आप पैक और अपलोड होते हैं
- **Results delivery** - प्रशिक्षित मॉडल HuggingFace, S3 या लोकल में डाउनलोड किए जा सकते हैं
- **Cost tracking** - provider‑wise खर्च और job लागत ट्रैक करें, spending limits के साथ
- **Config snapshots** - optional रूप से git के साथ training configs को version-control करें

## Git Mirror · Cloudflare Artifacts {#git-mirror-artifacts}

1. **Cloud → Cloudflare → Overview** में खाता आईडी और **Artifacts Read and Edit** अनुमतियों वाला API टोकन सहेजें। R2 या Workers के लिए इस्तेमाल होने वाली अनुमतियाँ भी बनाए रखें।
2. **Settings → Backups** में **Git Mirror** चालू करें। Git Mirror खोलें, ज़रूरत हो तो स्थानीय रिपॉज़िटरी शुरू करें और **Remote type** में **Cloudflare Artifacts** चुनें।
3. नेमस्पेस और रिपॉज़िटरी का नाम भरें। केवल नई रिपॉज़िटरी के लिए **Create a new repository** चुनें। कनेक्ट करने पर `origin` बदलता है और उस समय कोई कमिट ट्रांसफ़र नहीं होता।
4. साझा करने से पहले ब्रांच और इतिहास जाँचें। मैन्युअल ट्रांसफ़र के लिए **Allow push/pull** चालू करें। अपने आप पुश करने के लिए **Auto-commit on save** और **Push after snapshot** चालू करके सहेजें। हर ट्रांसफ़र में थोड़े समय के लिए मान्य रिपॉज़िटरी टोकन इस्तेमाल होता है। पुश विफल होने पर स्थानीय कमिट सुरक्षित रहता है।

## साझा खर्च सीमा {#spending-limits}

**Cloud** में **Replicate → Manage limit** या **Vast.ai → Configuration** खोलें। व्यवस्थापक हर प्रदाता के लिए पिछले 24 घंटे, 7 दिन या 30 दिन की खर्च सीमा अमेरिकी डॉलर में तय कर सकते हैं। यह सीमा सभी उपयोगकर्ताओं के लिए साझा है। व्यक्तिगत कोटे में सभी प्रदाताओं का खर्च जुड़ता है। जॉब का इतिहास हटाने पर भी खर्च दर्ज रहता है।

**Warn only** नए काम की अनुमति देता है। **Block new spending** नया काम स्वीकार करने से पहले अब तक के खर्च और आरक्षित राशि की जाँच करता है। SimpleTuner, Replicate के अनुमानित समय के लिए राशि आरक्षित करता है। इतिहास न हो तो एक मिनट की राशि रखता है। किराये के लिए बताई गई दर पर एक मिनट की राशि आरक्षित होती है। Vast से बिल मिलने पर ट्रैक किए गए संसाधनों की संबंधित अवधि के अनुमान की जगह बिल की राशि ली जाती है।

डिफ़ॉल्ट रूप से चल रहा काम जारी रहता है। रोक सक्षम करने के बाद, आप खर्च सीमा तक पहुँचने पर प्रबंधित प्रेडिक्शन रद्द करने या इंस्टेंस रोकने का विकल्प अलग से चुन सकते हैं। प्रशिक्षण की प्रगति खो सकती है। स्टोरेज का शुल्क जारी रह सकता है। निगरानी के लिए सर्वर चालू होना और प्रदाता तक पहुँच होना ज़रूरी है। देर से आने वाले शुल्क और लंबे जॉब के कारण खर्च सीमा से अधिक हो सकता है।

## पूल से एक वर्कर शुरू करें

किसी भी प्रदाता के पेज पर **Cloud → Worker Pools → Members** खोलें। पहले पूल को नाम दें या दूसरा पूल बनाने के लिए **New pool** चुनें। Vast.ai का भरोसेमंद होस्ट या Replicate का हार्डवेयर प्रोफ़ाइल और वर्कर के साथ काम करने वाला Advanced Trainer संस्करण चुनें। पहला सदस्य जोड़ते ही पूल आपके खाते में सहेजा जाता है। एक ही पूल में दोनों प्रदाताओं को रख सकते हैं। वर्कर शुरू करने से पहले Remote Access कनेक्ट करें और हर प्रदाता के क्रेडेंशियल सेट करें। Replicate पर प्रेडिक्शन अधिकतम छह घंटे चल सकता है।

हर पूल के लिए **Pricing priority** चुनें। बदलाव अपने आप सेव हो जाते हैं।

- **Lowest estimated total** (डिफ़ॉल्ट) में प्रति घंटे की मूल दर और अनुमानित ट्रांसफ़र लागत का सबसे कम योग पहले आता है।
- **Most GPU memory per dollar** में सभी GPU की कुल मेमोरी को प्रति घंटे की अनुमानित कुल लागत से भाग देते हैं। उदाहरण के लिए, 2 डॉलर प्रति घंटे पर 80 GiB का मान 40 GiB·h/डॉलर है, इसलिए यह 1 डॉलर प्रति घंटे पर 24 GiB से पहले आता है। प्रशिक्षण की गति वर्कलोड पर निर्भर करती है।
- **Lowest base rate** में ट्रांसफ़र से पहले की सबसे कम मूल दर को प्राथमिकता मिलती है।
- **Lowest estimated transfer cost** में अपेक्षित अपलोड और डाउनलोड की सबसे कम कुल लागत पहले आती है। Replicate की पूरी दर मूल लागत में गिनी जाती है। ट्रैफ़िक शून्य होने पर सभी ऑफ़र की अनुमानित ट्रांसफ़र लागत शून्य होती है।

बराबरी पर कम कुल लागत वाला ऑफ़र पहले आता है। प्रति घंटे की सीमा शुरू में सबसे कम अनुमानित कुल लागत के बराबर होती है और इसमें हमेशा ट्रांसफ़र लागत शामिल होती है। महँगे ऑफ़र को मंज़ूरी देने के लिए सीमा बढ़ाएँ। दोबारा प्रयास करते समय हर डिप्लॉयमेंट में मंज़ूरी के समय की प्राथमिकता बनी रहती है।

1. **Compare & start** में पूल, GPU की संख्या, हर GPU की न्यूनतम VRAM और किराये की न्यूनतम अवधि चुनें। Vast.ai का नेटवर्क खर्च जोड़ने के लिए अनुमानित ट्रैफ़िक डालें। Replicate के लिए कॉन्फ़िगर की गई हार्डवेयर दर लागू होती है और अधिकतम अवधि छह घंटे है।
2. **Compare offers** चुनें और अनुमानित प्रति घंटा कीमत की ऊपरी सीमा तथा कनेक्शन का टाइमआउट तय करें। **Start paid worker** सूची में दिख रहे योग्य ऑफ़र को मंज़ूरी देता है। ऑर्केस्ट्रेटर हर प्रयास से पहले कीमत और उपलब्धता जाँचता है। वास्तविक ट्रांसफ़र खर्च बदल सकता है।
3. **Launch history** में प्रगति देखें। ऑफ़र अस्वीकार होने पर प्राथमिकता के क्रम में अगला स्वीकृत ऑफ़र आज़माया जाता है। अगर वर्कर कनेक्ट नहीं होता, तो SimpleTuner किराया समाप्त होने की पुष्टि करता है और इस डिप्लॉयमेंट में उस सदस्य को छोड़ देता है। अगर नतीजा अनिश्चित है, तो अगला प्रयास रुक जाता है। दोबारा कोशिश करने से पहले प्रदाता से जाँचें।

**Cancel startup** आगे के प्रयास रोकता है और लंबित किराया समाप्त करता है। डायलॉग बंद करने पर प्रक्रिया जारी रहती है। कनेक्ट होने पर **Run** खोलें और **GPU Workers** में वर्कर चुनें। प्रदाता के पेज पर किराया समाप्त करें। स्वचालित बदलाव केवल स्टार्टअप तक सीमित है। होस्ट के स्थानीय वॉल्यूम या केवल स्टोरेज के लिए कोई खास Vast.ai ऑफ़र चुनें।

## Vast.ai पर GPU खोजना

**Cloud → Vast.ai → Find GPUs** खोलें और GPU की संख्या, हर GPU की न्यूनतम VRAM और किराये की न्यूनतम अवधि चुनें। खोज में आधिकारिक CUDA 13.2 worker image के साथ काम करने वाले सत्यापित ऑन-डिमांड होस्ट दिखते हैं। प्रति घंटे की अनुमानित कीमत 60 GB डिस्क वाले पूरे इंस्टेंस की है। किराये की अवधि बताती है कि होस्ट अभी कितने समय तक उपलब्ध है।

**Min download** और **Min upload** में डाउनलोड और अपलोड की न्यूनतम गति अलग-अलग Mbps में सेट करें। किसी दिशा में न्यूनतम गति की शर्त हटाने के लिए उसका फ़ील्ड खाली छोड़ें या शून्य डालें। डिप्लॉयमेंट के समय भी वर्कर को इन शर्तों को पूरा करना होगा। पूल में खोजते समय उन प्रदाताओं को शामिल नहीं किया जाता जो माँगी गई गति की जानकारी नहीं देते।

इंस्टेंस पर डाउनलोड और उससे अपलोड होने वाले डेटा की अनुमानित मात्रा TiB प्रति घंटे में दर्ज करें। तालिका दोनों दिशाओं की लागत को प्रति घंटे के मूल किराये में जोड़ती है। मूल किराये की तुलना करने के लिए दोनों मात्राएँ शून्य रखें।

Vast सबसे कम मूल किराये वाले अधिकतम 20 ऑफ़र लौटाता है। शुरुआत में तालिका प्रति घंटे की अनुमानित लागत के अनुसार क्रमबद्ध होती है। किसी कॉलम के अनुसार क्रमबद्ध करने के लिए उसका शीर्षक चुनें। क्रम उलटने के लिए उसे फिर से चुनें। सभी पेजों के नतीजे छाँटने के लिए देश के फ़िल्टर और खोज बॉक्स को एक साथ इस्तेमाल करें।

होस्ट और मशीन के ID, किराये की अवधि और डिस्क व नेटवर्क की दरें देखने के लिए ऑफ़र खोलें। **Add to pool** से होस्ट सहेजें। खोज से पहले **Worker pool** चुनने पर केवल उस पूल के Vast.ai होस्ट दिखेंगे। सदस्य बदलने के लिए **Worker Pools → Members** खोलें।

एक या अधिक पेज पर ऑफ़र चुनें, नए पूल का नाम दर्ज करें या कोई मौजूदा पूल चुनें और **Add selected to pool** पर क्लिक करें। हेडर का चेकबॉक्स केवल मौजूदा पेज के ऑफ़र चुनता है। जो ऑफ़र नहीं जुड़ पाए, वे चुने रहते हैं ताकि आप फिर से कोशिश कर सकें।

अगर आपके पास वर्कर प्रबंधन की अनुमति है, तो दोनों तरीकों से चुनी गई हर मशीन मैन्युअल सेटअप के लिए **GPU Workers** में भी पंजीकृत होती है। संवाद बंद करने से पहले हर नया टोकन कॉपी कर लें। उसी मशीन को दूसरे पूल में जोड़ने पर आपके मौजूदा वर्कर और उसके टोकन का दोबारा उपयोग होता है। किसी भी तरीके से कोई इंस्टेंस किराये पर नहीं लिया जाता।

**Instances** में जुड़े हुए Vast.ai खाते के सभी मौजूदा किराये दिखते हैं, जिनमें रुके हुए इंस्टेंस भी शामिल हैं। **Launch history** में केवल पूल से शुरू किए गए वर्कर दिखते हैं। ऑफ़र या इंस्टेंस पर **Ban host** चुनें या **Host bans** में कोई ज्ञात होस्ट चुनें। कारण दर्ज करने पर होस्ट आपके सभी पूल से हट जाएगा और प्रतिबंध हटने तक खोज में नहीं दिखेगा। मौजूदा किराये जारी रहेंगे।

खोज के लिए कुंजी की ज़रूरत नहीं है। **Configuration → Test access** से सक्रिय कुंजी जाँचें। ऑफ़र पर **Register GPU worker** चुनें। **Register only** से [मैन्युअल सेटअप](../../DOCKER.hi.md) के लिए टोकन मिलता है। Remote Access कनेक्ट करने और Vast कुंजी सेट करने पर आप सशुल्क इंस्टेंस शुरू कर सकते हैं या **Deploy storage only** चुनकर ट्रेनर इमेज वाला रुका हुआ इंस्टेंस माँग सकते हैं। पहली बार शुरू करने पर ट्रेनर इमेज डाउनलोड हो सकती है। स्टोरेज और ट्रांसफ़र का शुल्क लगता है। GPU उपलब्ध होने पर Vast.ai में इंस्टेंस शुरू करें। वर्कर का कनेक्शन जाँचने के लिए डायलॉग खुला रखें। वर्कर तैयार होने पर **Run** खोलें और **GPU Workers** में उसे चुनें। शुल्क रोकने के लिए Vast.ai में इंस्टेंस नष्ट करें। वर्कर हटाने या होस्ट पर रोक लगाने के बाद भी किराया जारी रहता है।

अलग से पंजीकृत Vast.ai वर्कर के लिए **GPU Workers → Configure Worker → Storage → Image profile** खोलें। **Standard** या **Development** चुनें, फिर **Version** जाँचें और उपलब्ध कार्रवाई की पुष्टि करें। इंस्टेंस हट चुका हो तो **Save image** चुनी गई इमेज अगले रेंटल के लिए सेव करता है। बदलाव के दौरान SimpleTuner नए जॉब सौंपना रोकता है और मैन्युअल रोक को बरकरार रखता है। कनेक्शन सेटिंग्स खो जाने पर इंस्टेंस रोकें, Remote Access कनेक्ट करें और लॉन्च विफल होने के संदेश में **Repair worker** चुनें। टोकन बदलने की पुष्टि करें और तैयार होने पर जॉब फिर से सबमिट करें। दोनों में से कोई भी कार्रवाई करने से पहले जुड़े हुए वॉल्यूम के बाहर की फ़ाइलों का बैकअप लें। Vast.ai कंटेनर को दोबारा बना सकता है।

रुके हुए वर्कर को शुरू करने के लिए **Start paid GPU and run** चुनें। अगर Vast अनुरोध अस्वीकार करता है, तो SimpleTuner जाँचता है कि GPU का अनुरोध अभी भी लंबित है या नहीं और Vast से पुष्टि मिलने तक उसे रोकने का प्रयास करता है। कतार खाली होने पर GPU रुक जाता है लेकिन डिस्क का शुल्क जारी रहता है।

स्टैंडअलोन वर्कर के लिए SimpleTuner, Vast को संसाधन आवंटित करने और कंटेनर लोड करने के लिए अधिकतम 15 मिनट देता है। जब Vast बताता है कि कंटेनर चल रहा है, तो वर्कर को कनेक्ट होने के लिए पाँच मिनट मिलते हैं। किसी भी चरण की समय सीमा समाप्त होने पर SimpleTuner प्रतीक्षारत जॉब को विफल चिह्नित करता है और इंस्टेंस रोकने का अनुरोध करता है। **GPU Workers** में प्रति घंटे की दर के नीचे कंटेनर की स्थिति दिखती है। जब तक Vast इंस्टेंस रुकने की पुष्टि नहीं करता, वर्कर की स्थिति **stopping** रहती है।

अगर आपने इंस्टेंस मिटा दिया है, तो अगली बार भुगतान करके शुरू करने पर उसी मशीन को GPU और डिस्क की सहेजी गई दरों के भीतर फिर से किराए पर लिया जा सकता है। पुराने वर्कर या बढ़ी हुई दरों के लिए नया अनुमान ज़रूरी है। सूचना में GPU की संख्या, इमेज, वॉल्यूम और शुल्क जाँचें। उन सीमाओं को मंज़ूर करके सबमिट किया गया जॉब शुरू करने के लिए **Recreate and run** चुनें। SimpleTuner किराए पर लेने से पहले फिर से कीमत जाँचता है। नई डिस्क खाली होती है। सहेजा गया वॉल्यूम दोबारा जोड़ने के लिए उपलब्ध होना चाहिए।

**GPU Workers** में कनेक्शन और प्रति घंटे का शुल्क देखने के लिए पंक्ति खोलें। Replicate की दरें अनुमानित हैं। अलग से पंजीकृत और रुके हुए Vast इंस्टेंस पर **Delete stopped instance** चुनने से उसकी डिस्क स्थायी रूप से मिट जाती है और वर्कर पंजीकृत रहता है। अलग से किराए पर लिए गए वॉल्यूम का शुल्क जारी रहता है।

वेब इंटरफ़ेस में नए Vast पंजीकरण के लिए **Delete stopped instances** पहले से चुना होता है। कतार खाली होने पर SimpleTuner इंस्टेंस को रोकने का अनुरोध करता है और 15 मिनट बाद उसे मिटाने का समय तय करता है। ऑर्केस्ट्रेटर वर्कर की स्थिति जाँचते समय यह समय देखता है। नया जॉब शुरू करने से टाइमर रद्द हो जाता है। जॉब के बीच डिस्क रखने के लिए विकल्प हटाएँ। मौजूदा पंजीकरण नहीं बदलते।

वॉल्यूम देखने, किराये पर लेने या हटाने के लिए Vast.ai टैब में **Volumes** खोलें। सर्वर पर `VAST_API_KEY` सेट होने पर SimpleTuner उसी key का इस्तेमाल करता है। अन्यथा यह Vast.ai टैब में सहेजी गई निजी key का इस्तेमाल करता है। **Find GPUs on this host** से उसी मशीन के GPU खोजें। Vast.ai पर इंस्टेंस लेते समय वॉल्यूम को जोड़कर `/workspace` पर माउंट करें। इंस्टेंस हटाने के बाद भी वॉल्यूम का शुल्क जारी रहता है।

किसी दूसरी मशीन पर ट्रेनिंग जारी रखने के लिए पूरा checkpoint, उसका manifest और ट्रेनिंग स्टेट Cloudflare R2 पर प्रकाशित करें। `provider: s3`, `region: auto`, अपना निजी बकेट और R2 का S3 endpoint इस्तेमाल करें। नए worker को S3 credentials दें और `resume_from_checkpoint` में checkpoint की URI सेट करें। मॉडल, डेटासेट कॉन्फ़िगरेशन और ट्रेनिंग टोपोलॉजी समान रखें।

## Key Concepts

Cloud training उपयोग करने से पहले ये तीन बातें समझें:

### 1. आपके डेटा के साथ क्या होता है

जब आप cloud job सबमिट करते हैं:

1. **Datasets पैक किए जाते हैं** - local datasets (`type: "local"`) zip होते हैं और आपको summary दिखता है
2. **Provider पर अपलोड** - आपकी सहमति के बाद zip सीधे cloud provider पर जाती है
3. **Training चलता है** - cloud GPUs पर आपके samples ट्रेन होने से पहले मॉडल को डाउनलोड करना पड़ सकता है
4. **डेटा हटाया जाता है** - training के बाद अपलोड किया गया डेटा provider servers से हट जाता है और आपका मॉडल deliver किया जाता है

**Upload limit (Replicate):** Packaged archive 100 MiB या उससे कम होना चाहिए। इससे बड़े uploads submission से पहले block हो जाते हैं।

**Security notes:**
- आपका API token कभी आपकी मशीन से बाहर नहीं जाता
- Sensitive files (.env, .git, credentials) स्वतः exclude हो जाती हैं
- हर job से पहले आप uploads की समीक्षा और सहमति देते हैं

### 2. प्रशिक्षित मॉडल कैसे मिलेगा

Training एक मॉडल बनाता है जिसे कहीं deliver करना होता है। इनमें से एक कॉन्फ़िगर करें:

| Destination | Setup | Best For |
|-------------|-------|----------|
| **HuggingFace Hub** | `HF_TOKEN` env var सेट करें, Publishing tab में सक्षम करें | मॉडल शेयरिंग, आसान एक्सेस |
| **Local Download** | **Cloud → Replicate → Job updates → Cloudflare Tunnel** | Privacy, local workflows |
| **S3 Storage** | Publishing tab में endpoint कॉन्फ़िगर करें | टीम एक्सेस, archival |

Step‑by‑step सेटअप के लिए [Receiving Trained Models](TUTORIAL.md#receiving-trained-models) देखें।

### 3. Cost Model

Replicate GPU समय के प्रति सेकंड बिल करता है:

| Hardware | VRAM | Cost | Typical LoRA (2000 steps) |
|----------|------|------|---------------------------|
| L40S | 48GB | ~$3.50/hr | $5-15 |

**Billing तब शुरू होता है** जब training शुरू होती है और **तब रुकता है** जब यह पूरा या fail होता है।

**खुद को सुरक्षित रखें:**
- Cloud settings में spending limit सेट करें
- हर submission से पहले cost estimates दिखते हैं
- चल रहे jobs कभी भी cancel करें (आप उपयोग किए गए समय के लिए भुगतान करेंगे)

Pricing और limits के लिए [Costs](REPLICATE.md#costs) देखें।

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                   Web UI (Cloud and Job Queue)                  │
├─────────────────────────────────────────────────────────────────┤
│ Cloud · Providers and spending │  Job Queue · Jobs and runtime  │
└─────────────────────────────────────────────────────────────────┘
                               │
                    ┌──────────┴──────────┐
                    │   Cloud API Routes  │
                    │   /api/cloud/*      │
                    └──────────┬──────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         │                     │                     │
┌────────▼────────┐   ┌────────▼────────┐   ┌────────▼────────┐
│    JobStore     │   │ Upload Service  │   │    Provider     │
│  (Persistence)  │   │ (Data Packaging)│   │   Clients       │
└─────────────────┘   └─────────────────┘   └─────────────────┘
                                                     │
                             ┌───────────────────────┤
                             │                       │
                   ┌─────────▼─────────┐   ┌─────────▼─────────┐
                   │     Replicate     │   │  SimpleTuner.io   │
                   │    Cog Client     │   │   (Coming Soon)   │
                   └───────────────────┘   └───────────────────┘
```

## Supported Providers

| Provider | Status | Features |
|----------|--------|----------|
| [Replicate](REPLICATE.md) | Supported | Cost tracking, live logs, webhooks |
| [Worker Orchestration](../server/WORKERS.md) | Supported | Self-hosted distributed workers, कोई भी GPU |
| SimpleTuner.io | Coming Soon | SimpleTuner टीम द्वारा managed training service |

### Worker Orchestration

Self-hosted distributed training के लिए [Worker Orchestration Guide](../server/WORKERS.md) देखें। Workers यहाँ चल सकते हैं:

- On‑premise GPU servers
- Cloud VMs (any provider)
- Spot instances (RunPod, Vast.ai, Lambda Labs)

Workers आपके SimpleTuner orchestrator के साथ register होते हैं और jobs अपने आप प्राप्त करते हैं।

## Data Flow

### Job सबमिट करना

1. **Config Preparation** - आपकी training config serialize होती है
2. **Data Packaging** - Local datasets (`type: "local"`) zip होते हैं
3. **Upload** - Zip Replicate के file hosting पर अपलोड होती है
4. **Submission** - Job cloud provider को submit होता है
5. **Tracking** - Job status poll होता है और real‑time में अपडेट होता है

### परिणाम प्राप्त करना

परिणाम इस प्रकार deliver किए जा सकते हैं:

1. **HuggingFace Hub** - प्रशिक्षित मॉडल को आपके HuggingFace अकाउंट पर push करें
2. **S3-Compatible Storage** - किसी भी S3 endpoint (AWS, MinIO, आदि) पर अपलोड करें
3. **Local Download** - SimpleTuner में एक built‑in S3‑compatible endpoint है जो uploads को लोकल पर प्राप्त करता है

## Data Privacy & Consent

जब आप cloud job submit करते हैं, SimpleTuner अपलोड कर सकता है:

- **Training datasets** - `type: "local"` वाले datasets की images/files
- **Configuration** - आपके training parameters (learning rate, model settings, आदि)
- **Captions/metadata** - datasets से जुड़े कोई भी text files

डेटा सीधे cloud provider (जैसे Replicate file hosting) पर अपलोड होता है। यह SimpleTuner के servers के जरिए नहीं जाता।

### Consent Settings

Cloud tab में आप data upload व्यवहार कॉन्फ़िगर कर सकते हैं:

| Setting | Behavior |
|---------|----------|
| **Always Ask** | हर upload से पहले datasets सूचीबद्ध करते हुए confirmation dialog दिखाएँ |
| **Always Allow** | trusted workflows के लिए confirmation skip करें |
| **Never Upload** | cloud training बंद करें (केवल local) |

## Local S3 Endpoint

SimpleTuner में trained models प्राप्त करने के लिए built‑in S3‑compatible endpoint शामिल है:

```
PUT /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}  (list objects)
GET /api/cloud/storage  (list buckets)
```

Files डिफ़ॉल्ट रूप से `~/.simpletuner/cloud_outputs/` में स्टोर होती हैं।

आप credentials मैन्युअली सेट कर सकते हैं; यदि नहीं करते, तो प्रत्येक training job के लिए ephemeral credentials स्वतः बनते हैं, जो अनुशंसित तरीका है।

यह "download only" मोड को सक्षम करता है जहाँ आप:
1. अपने local SimpleTuner instance की ओर एक webhook URL सेट करते हैं
2. SimpleTuner S3 publishing settings को auto‑configure करता है
3. Trained models वापस आपकी मशीन पर अपलोड हो जाते हैं

ऑर्केस्ट्रेटर की टनल कनेक्ट करने या मौजूदा टनल इस्तेमाल करने के लिए **Cloud → Replicate → Job updates** में **Cloudflare Tunnel** खोलें। सार्वजनिक URL सहेजने के लिए **Use tunnel for Replicate** दबाएँ। किसी मौजूदा सर्वर का HTTPS मूल पता भी **Public URL** में डाल सकते हैं। हाथ से दर्ज किया गया पता लागू करने के लिए **Save URL** चुनें।

## नए Providers जोड़ना

Cloud सिस्टम extensibility के लिए डिज़ाइन किया गया है। नया provider जोड़ने के लिए:

1. `CloudTrainerService` implement करने वाली नई client class बनाएँ:

```python
from .base import CloudTrainerService, CloudJobInfo, CloudJobStatus

class NewProviderClient(CloudTrainerService):
    @property
    def provider_name(self) -> str:
        return "new_provider"

    @property
    def supports_cost_tracking(self) -> bool:
        return True  # or False

    @property
    def supports_live_logs(self) -> bool:
        return True  # or False

    async def validate_credentials(self) -> Dict[str, Any]:
        # Validate API key and return user info
        ...

    async def list_jobs(self, limit: int = 50) -> List[CloudJobInfo]:
        # List recent jobs from the provider
        ...

    async def run_job(self, config, dataloader, ...) -> CloudJobInfo:
        # Submit a new training job
        ...

    async def cancel_job(self, job_id: str) -> bool:
        # Cancel a running job
        ...

    async def get_job_logs(self, job_id: str) -> str:
        # Fetch logs for a job
        ...

    async def get_job_status(self, job_id: str) -> CloudJobInfo:
        # Get current status of a job
        ...
```

2. cloud routes में provider register करें
3. नए provider tab के लिए UI elements जोड़ें

## Files & Locations

जॉब का इतिहास, कतार और प्रदाता की सेटिंग एक साथ `<state root>/cloud/jobs.db` में रखी जाती हैं। हर प्लेटफ़ॉर्म का डिफ़ॉल्ट पथ और बैकअप के निर्देश [डेटाबेस का स्थान](OPERATIONS_TUTORIAL.md#database-location) में देखें।

| Path | Description |
|------|-------------|
| `~/.simpletuner/cloud_outputs/` | Local S3 endpoint storage |

## Troubleshooting

### "REPLICATE_API_TOKEN not set"

SimpleTuner शुरू करने से पहले environment variable सेट करें:

```bash
export REPLICATE_API_TOKEN="r8_..."
simpletuner server
```

### Data upload fails

- अपना internet connection जांचें
- dataset paths मौजूद हैं या नहीं देखें
- browser console में errors देखें
- cloud provider पर पर्याप्त credits और permissions सुनिश्चित करें

### Webhook परिणाम नहीं प्राप्त कर रहा

- सुनिश्चित करें कि आपका local instance publicly accessible है
- webhook URL सही है या नहीं जांचें
- firewall rules incoming connections की अनुमति दें

## Current Limitations

Cloud training सिस्टम **single‑shot training jobs** के लिए डिज़ाइन किया गया है। निम्न फीचर्स फिलहाल समर्थित नहीं हैं:

### Workflow / Pipeline Jobs (DAGs)

SimpleTuner job dependencies या multi‑step workflows सपोर्ट नहीं करता जहाँ एक job का आउटपुट दूसरे में जाता है। हर job independent और self‑contained है।

**यदि आपको workflows चाहिए:**
- external orchestration tools (Airflow, Prefect, Dagster) उपयोग करें
- REST API के जरिए jobs chain करें
- Airflow integration उदाहरण के लिए [ENTERPRISE.md](../server/ENTERPRISE.md#external-orchestration-airflow) देखें

### रुकी हुई ट्रेनिंग फिर शुरू करना

प्रबंधित वर्कर पर जॉब को रोकने से पहले [टिकाऊ चेकपॉइंट का अनुरोध करें](../../api/TUTORIAL.md#request-a-durable-worker-checkpoint)। सफल सेव की रसीद आने तक प्रतीक्षा करें और जाँचें कि नया वर्कर पूरा चेकपॉइंट पढ़ सकता है। `resume_from_checkpoint` को चेकपॉइंट के URI पर सेट करें और उसी मॉडल, डेटासेट कॉन्फ़िगरेशन और ट्रेनिंग टोपोलॉजी के साथ नया रन शुरू करें। जॉब पहले से रुक चुकी हो तो रुकावट से पहले सेव किया गया पूरा चेकपॉइंट इस्तेमाल करें।

Replicate को सीधे भेजी गई हर जॉब स्वतंत्र है। कोई रन रुकने पर संगत ट्रेनिंग कॉन्फ़िगरेशन और नए रन की पहुँच में मौजूद पूरे चेकपॉइंट के साथ नई जॉब सबमिट करें। अपने आप फ़ेलओवर और चेकपॉइंट से बहाली के लिए अलग ऑर्केस्ट्रेशन की ज़रूरत होती है।

## See Also

### Cloud Training

- [Cloud Training Tutorial](TUTORIAL.md) - शुरू करने के लिए गाइड
- [Replicate Integration](REPLICATE.md) - Replicate provider setup
- [Job Queue](../../JOB_QUEUE.md) - Job scheduling और concurrency
- [Operations Guide](OPERATIONS_TUTORIAL.md) - Production deployment

### Multi-User Features (local और cloud दोनों पर लागू)

- [Enterprise Guide](../server/ENTERPRISE.md) - SSO, approvals, और governance
- [External Authentication](../server/EXTERNAL_AUTH.md) - OIDC और LDAP सेटअप
- [Audit Logging](../server/AUDIT.md) - Security event logging

### General

- [Local API Tutorial](../../api/TUTORIAL.md) - REST API के जरिए local training
- [Datasets Documentation](../../DATALOADER.md) - Dataloader configs समझना
