# SimpleTuner के लिए Docker

यह Docker कॉन्फ़िगरेशन Runpod, Vast.ai, और अन्य Docker‑compatible hosts सहित विभिन्न प्लेटफ़ॉर्म्स पर SimpleTuner एप्लिकेशन चलाने के लिए एक व्यापक वातावरण प्रदान करता है। इसे उपयोग में आसानी और मजबूती के लिए ऑप्टिमाइज़ किया गया है, और इसमें मशीन‑लर्निंग प्रोजेक्ट्स के लिए आवश्यक टूल्स और लाइब्रेरीज़ शामिल हैं।

## प्रकाशित इमेज डाउनलोड करें और चलाएँ

जिस Linux x86-64 मशीन पर Docker को NVIDIA GPU का ऐक्सेस है, उस पर ये कमांड CUDA 13.2 की इमेज डाउनलोड करती हैं और WebUI शुरू करती हैं।

```bash
docker pull ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
docker run --gpus all -p 127.0.0.1:8001:8001 ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
```

Docker चलाने वाली मशीन पर [WebUI](http://localhost:8001) खोलें। प्रकाशित टैग [GitHub Container Registry](https://ghcr.io/bghira/simpletuner) पर देखें।

Vast.ai वर्कर रजिस्टर करते समय या **GPU Workers → Configure Worker → Storage → Image profile** में **Development** चुनें। पुष्टि करने से पहले वर्शन जाँचें। कंटेनर को दोबारा बनाने पर माउंट किए गए वॉल्यूम के बाहर की फ़ाइलें मिट जाती हैं। अगर इंस्टेंस हट चुका है, तो अगली बार किराए पर लेते समय यह चयन लागू होगा।

`ghcr.io/bghira/simpletuner-devel:5.2.0-cu132-vast.1` — इस पहले टैग के लिए दोनों रिपॉज़िटरी में एक ही पूर्ण इमेज है। आगे की रिलीज़ में स्टैंडर्ड इमेज छोटी होगी।

## कंटेनर फीचर्स

- Standard में ट्रेनिंग एक्सटेंशन के लिए CUDA कंपाइलर शामिल है। Development में इसके साथ Nsight Systems, Nsight Compute, CUDA-GDB और Compute Sanitizer भी मिलते हैं।
- Git, Git LFS, FFmpeg, SSH और CUDA एक्सटेंशन के लिए ज़रूरी कंपाइलर।
- Python 3.12 और प्रोजेक्ट के CUDA एक्स्ट्रा वाली CUDA 13.2 PyTorch डिपेंडेंसी। बिल्ड मौजूदा चेकआउट इंस्टॉल करता है।
- Hugging Face और W&B की क्रेडेंशियल रनटाइम एनवायरनमेंट से पढ़ी जाती हैं।

## शुरू करें

### WSL के जरिए Windows OS समर्थन (प्रयोगात्मक)

निम्न गाइड को Dockerengine इंस्टॉल किए हुए WSL2 Distro में टेस्ट किया गया था।


### 1. कंटेनर बनाना

रिपॉज़िटरी क्लोन करें और Dockerfile वाली डायरेक्टरी में जाएँ। Docker इमेज इस तरह बनाएं:

```bash
docker build --platform linux/amd64 -t simpletuner .
docker build --platform linux/amd64 --build-arg IMAGE_VARIANT=devel -t simpletuner-devel .
```

### 2. कंटेनर चलाना

GPU समर्थन के साथ कंटेनर चलाने के लिए:

```bash
docker run --gpus all -it -p 127.0.0.1:8001:8001 simpletuner
```

Docker होस्ट पर `http://localhost:8001` खोलकर WebUI का इस्तेमाल करें। SSH के लिए कंटेनर के पोर्ट 22 को लोकल पोर्ट से मैप करें और पब्लिक की दें।

### 3. Environment variables

बाहरी टूल्स के साथ इंटीग्रेशन के लिए, कंटेनर Huggingface और WandB tokens के environment variables सपोर्ट करता है। रनटाइम पर इन्हें ऐसे पास करें:

```bash
docker run --gpus all -e HF_TOKEN='your_token' -e WANDB_API_KEY='your_token' -it -p 127.0.0.1:8001:8001 simpletuner
```

### 4. Data volumes

होस्ट और कंटेनर के बीच persistent storage और डेटा शेयरिंग के लिए, डेटा वॉल्यूम माउंट करें:

```bash
docker run --gpus all -v /path/on/host:/workspace -it -p 127.0.0.1:8001:8001 simpletuner
```

### 5. SSH एक्सेस

ऊपर बनाई गई इमेज किसी भी कमांड के साथ `sshd` शुरू करती है। हर कंटेनर की अलग पहचान के लिए `ssh-keygen -A` सिर्फ़ वे होस्ट कुंजियाँ बनाता है जो मौजूद नहीं हैं। SSH का सेटअप और स्टार्टअप छोड़ने के लिए `SIMPLETUNER_DISABLE_SSH=1` सेट करें। Vast.ai पर वर्कर डिप्लॉय करते समय SimpleTuner इसे अपने आप सेट करता है।

लॉग इन के लिए पब्लिक की ज़रूरी है। इसे `SSH_PUBLIC_KEY` (Vast.ai) या `PUBLIC_KEY` (Runpod) में दें या कंटेनर में `~/.ssh/authorized_keys` माउंट करें। दोनों वेरिएबल खाली हों तो स्टार्टअप के बाद भी कुंजियाँ जोड़ सकते हैं। पासवर्ड से लॉग इन बंद है। प्रकाशित `5.2.0-cu132-vast.1` इमेज में SSH तभी शुरू होता है जब आप पब्लिक की वाला वेरिएबल सेट करके `simpletuner server` चलाते हैं।

Vast.ai पर इन सेटिंग्स के लिए [Entrypoint मोड](https://docs.vast.ai/guides/instances/docker-environment#launch-modes) (`args`) चुनें। SSH और Jupyter मोड इमेज का एंट्रीपॉइंट बदल देते हैं। अगर Vast पर `no hostkeys available` दिखे, तो होस्ट कुंजियाँ बनाने और SSH को फिर से शुरू करने के लिए **On-start Script** में यह कमांड जोड़ें।

```bash
mkdir -p /etc/ssh /run/sshd && ssh-keygen -A && service ssh start
```

### 6. SimpleTuner का उपयोग

SimpleTuner pre‑installed और ready है। आप सीधे training commands चला सकते हैं:

```bash
simpletuner configure
simpletuner train
```

कॉन्फ़िगरेशन और सेटअप के लिए [इंस्टॉलेशन दस्तावेज़](INSTALL.md) और [क्विकस्टार्ट गाइड्स](QUICKSTART.md) देखें।

### इमेज को GPU वर्कर की तरह चलाएँ

यह उदाहरण SSH बंद करके वर्कर को WebUI के बिना फ़ोरग्राउंड में चलाता है। ऑर्केस्ट्रेटर का URL और वर्कर क्रेडेंशियल दें। वर्कर को सिर्फ़ ऑर्केस्ट्रेटर तक आउटबाउंड कनेक्शन चाहिए।

```bash
docker run --rm --gpus all --shm-size=16g \
  -e SIMPLETUNER_DISABLE_SSH=1 \
  -e SIMPLETUNER_ORCHESTRATOR_URL \
  -e SIMPLETUNER_WORKER_TOKEN \
  simpletuner simpletuner worker
```

Vast.ai में Entrypoint मोड चुनें और कंटेनर कमांड के रूप में `simpletuner worker` दें। SSH और Jupyter मोड इमेज के एंट्रीपॉइंट को बदल देते हैं। Runpod में Pod टेम्पलेट में यही कमांड इस्तेमाल करें।

किसी खास मशीन पर स्टोरेज किराए पर लेने के लिए **GPU Workers → Configure Worker → Storage** खोलें। पुष्टि करते ही Vast.ai शुल्क लेना शुरू कर देता है। प्रबंधित वर्कर के लिए SimpleTuner नए वॉल्यूम का चयन सहेजता है। जब उसी मशीन पर पुराने इंस्टेंस की जगह नया इंस्टेंस किराए पर लिया जाता है, तब यह वॉल्यूम जुड़ता है। आप कोई मौजूदा वॉल्यूम भी चुन सकते हैं जो किसी इंस्टेंस से जुड़ा नहीं है। इंस्टेंस को रीस्टार्ट करने या कंटेनर को दोबारा बनाने पर मौजूदा माउंट बने रहते हैं। चयन हटाने पर भी शुल्क जारी रहता है। जिन वॉल्यूम की ज़रूरत नहीं है उन्हें **Vast.ai → Volumes** में हटा दें।

WebUI में **Vast.ai → Volumes** खोलें, वॉल्यूम वाली मशीन पर GPU खोजें और वर्कर तैनात करते समय **Store dataset copies and training caches on this volume** चुनें। यह विकल्प 5.2.0 इमेज का उपयोग करता है। स्थानीय फ़ाइलें भेजने के लिए प्रशिक्षण शुरू करते समय **Copy from this server** चुनें। वर्कर स्वीकृत प्रतियाँ और प्रबंधित डेटासेट के डिफ़ॉल्ट या सापेक्ष पथ वाले स्थानीय कैश `/workspace` के `simpletuner-data` फ़ोल्डर में रखता है। पूर्ण पथ, रिमोट स्टोरेज और आउटपुट सेटिंग्स अपरिवर्तित रहती हैं। सफ़ाई के दौरान वर्कर समाप्त अवधि वाली प्रतियाँ हटाता है। इंस्टेंस हटाने पर भी कैश बने रहते हैं। दोनों डिस्क पर खाली जगह जाँचें। वॉल्यूम हटाने तक Vast इसका शुल्क अलग से लेता है।

ऐसा NVIDIA होस्ट चुनें जिसका ड्राइवर CUDA 13.2 सपोर्ट करता हो। इमेज को प्रोवाइडर का डिफ़ॉल्ट बनाने से पहले लक्ष्य GPU पर जाँचें।

## अतिरिक्त कॉन्फ़िगरेशन

### कस्टम स्क्रिप्ट्स और कॉन्फ़िगरेशन्स

यदि आप custom startup scripts जोड़ना चाहते हैं या कॉन्फ़िगरेशन्स बदलना चाहते हैं, तो entry script (`docker-start.sh`) को अपने ज़रूरत के अनुसार बढ़ाएँ।

यदि कोई क्षमता इस सेटअप से हासिल नहीं हो सकती, तो कृपया नया issue खोलें।

### Docker Compose

रिपॉज़िटरी की `docker-compose.yml` फ़ाइल पोर्ट 8001 पर WebUI शुरू करती है और होस्ट के पोर्ट 2222 पर SSH उपलब्ध कराती है। यह `./config`, `./datasets` और `./output` को `/workspace/simpletuner` के अंतर्गत माउंट करती है। कमांड रिपॉज़िटरी की रूट डायरेक्टरी से चलाएँ।

```bash
docker compose up -d
docker compose exec simpletuner /bin/bash
```

> ⚠️ कृपया अपने WandB और Hugging Face tokens संभालते समय सावधान रहें! इन्हें निजी version‑control रिपॉज़िटरी में भी commit न करने की सलाह दी जाती है, ताकि वे लीक न हों। प्रोडक्शन उपयोग‑केस के लिए key management storage की सिफ़ारिश है, लेकिन यह इस गाइड के दायरे से बाहर है।
---

## समस्या समाधान

### CUDA Version Mismatch

**लक्षण**: एप्लिकेशन GPU का उपयोग नहीं कर पाता, या GPU‑accelerated कार्य चलाते समय CUDA libraries से जुड़े errors दिखाई देते हैं।

**कारण**: यह समस्या तब हो सकती है जब Docker कंटेनर के अंदर इंस्टॉल किया गया CUDA संस्करण होस्ट मशीन पर उपलब्ध CUDA driver संस्करण से मेल नहीं खाता।

**समाधान**:
1. **होस्ट पर CUDA Driver संस्करण जाँचें**: होस्ट मशीन पर इंस्टॉल CUDA driver का संस्करण जानने के लिए:
   ```bash
   nvidia-smi
   ```
   यह कमांड आउटपुट के top right पर CUDA संस्करण दिखाएगा।

2. **कंटेनर CUDA संस्करण मिलाएँ**: सुनिश्चित करें कि आपकी Docker इमेज में CUDA toolkit संस्करण होस्ट के CUDA driver के साथ संगत है। NVIDIA सामान्यतः forward compatibility देता है, लेकिन NVIDIA वेबसाइट पर विशिष्ट compatibility matrix देखें।

### SSH कनेक्शन समस्याएँ

**लक्षण**: SSH के जरिए कंटेनर से कनेक्ट नहीं हो पा रहा है।

**कारण**: SSH keys का गलत कॉन्फ़िगरेशन या SSH सेवा का ठीक से शुरू न होना।

**समाधान**:
1. **SSH कॉन्फ़िगरेशन जाँचें**: सुनिश्चित करें कि public SSH key कंटेनर के `~/.ssh/authorized_keys` में सही तरीके से जोड़ी गई है। साथ ही, कंटेनर में प्रवेश कर `service ssh status` चलाकर सुनिश्चित करें कि SSH सेवा चल रही है:
   ```bash
   service ssh status
   ```
2. लोकल कनेक्शन के लिए कंटेनर के पोर्ट 22 को Docker होस्ट के लूपबैक इंटरफ़ेस पर प्रकाशित करें। फिर दूसरे टर्मिनल में `ssh -p 2222 root@127.0.0.1` चलाएँ।
   ```bash
   docker run --gpus all -it -p 127.0.0.1:2222:22 -e SSH_PUBLIC_KEY="$(cat ~/.ssh/id_ed25519.pub)" simpletuner
   ```

### सामान्य सलाह

- **Logs और Output**: किसी भी error संदेश या warning के लिए कंटेनर लॉग्स और आउटपुट की समीक्षा करें।
- **दस्तावेज़ और फ़ोरम्स**: अधिक विस्तृत troubleshooting सलाह के लिए Docker और NVIDIA CUDA दस्तावेज़ देखें। आपके उपयोग किए जा रहे सॉफ़्टवेयर या dependencies से जुड़े community forums और issue trackers भी उपयोगी संसाधन हो सकते हैं।
